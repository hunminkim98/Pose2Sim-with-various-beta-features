#!/usr/bin/env python
# -*- coding: utf-8 -*-

'''
    ##################################################
    ## SAM3 OBJECT DETECTION                        ##
    ##################################################

    Detect any object described by a text prompt (eg 'ball', 'racket', 'red cone') with Meta's SAM3 (Segment Anything Model 3).
    Run this script directly to draw the detected boxes on a video and check detection quality.

    Requirements:
    - uv pip install "pose2sim[sam3]"
    - Request access at https://huggingface.co/facebook/sam3, then log in with `hf auth login`
    - A GPU is strongly recommended: on CPU, one detection takes several seconds

    SAM3 is released under the SAM License: https://github.com/facebookresearch/sam3/blob/main/LICENSE

    Usage:
        from Pose2Sim.Utilities import sam3_object_detection; sam3_object_detection.sam3_object_detection_func(input_video=r'<input_video_file>', prompts=['ball'])
        OR sam3_object_detection -i input_video_file --prompts ball
        OR sam3_object_detection -i input_video_file --prompts ball "red cone" -o output_video_file --device mps
'''


## INIT
import argparse
import logging
import threading
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from Pose2Sim.poseEstimation import setup_backend_device
from Pose2Sim.common import draw_bounding_box, colors, thickness, sort_people_sports2d, interpolate_zeros_nans


## CONSTANTS
SAM3_MODEL_ID = 'facebook/sam3'
SCORE_THRESHOLD = 0.3 # Same as the transformers default. On a sled video, 0.5 and 0.7 lost many frames with a weaker prompt ('sledge'), and 0.1 made IDs jump between objects
SAM3_LOCK = threading.Lock() # One SAM3 model is shared by all camera threads


## FUNCTIONS
@lru_cache(maxsize=1) # Load SAM3 (3.4 GB) only once and share it between cameras, to avoid excessive memory use
def load_sam3(torch_device, precision='float32'):
    '''
    Load the SAM3 processor and model.

    INPUTS:
    - torch_device: str. 'cuda', 'mps', or 'cpu'
    - precision: str. 'float32' (default) or 'bfloat16' (half the memory, faster on GPUs that support it)

    OUTPUTS:
    - processor: Sam3Processor
    - model: Sam3Model
    '''

    import torch
    from transformers import Sam3Model, Sam3Processor

    dtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16}[precision]
    logging.getLogger('httpx').setLevel(logging.WARNING) # Hide the HTTP requests logged by HuggingFace while checking and downloading the model
    processor = Sam3Processor.from_pretrained(SAM3_MODEL_ID)
    model = Sam3Model.from_pretrained(SAM3_MODEL_ID, dtype=dtype).to(torch_device).eval()
    logging.info(f'SAM3 loaded on {torch_device} ({precision}).')
    return processor, model


class Sam3Detector:
    '''
    Detect the objects described by text prompts (eg 'ball', 'red cone') with SAM3.
    detector(image) returns the boxes and scores found for each prompt.
    '''

    def __init__(self, prompts, device='auto', precision='float32'):
        '''
        INPUTS:
        - prompts: list of str. Objects to detect, eg ['ball', 'racket']
        - device: str. 'auto', 'cuda', 'rocm', 'mps', or 'cpu' (device key of the [pose] section in Config.toml)
        - precision: str. 'float32' or 'bfloat16' (precision key of the [pose] section in Config.toml)
        '''

        if precision not in ('float32', 'bfloat16'):
            logging.warning(f"Precision '{precision}' not recognized. Using float32.")
            precision = 'float32'
        try:
            _, self.torch_device = setup_backend_device(backend='torch', device=device)
            self.processor, self.model = load_sam3(self.torch_device, precision)
        except ImportError as e:
            raise ImportError('SAM3 object detection needs optional dependencies. Install them with: uv pip install "pose2sim[sam3]" (PyTorch, torchvision, transformers>=5.0)') from e
        if self.torch_device == 'cpu':
            logging.warning('SAM3 object detection runs on CPU: expect several seconds per frame. A GPU is strongly recommended.')
        self.text_inputs = {prompt: self.processor(text=prompt, return_tensors='pt').to(self.torch_device) for prompt in prompts}

    def __call__(self, image):
        '''
        INPUTS:
        - image: np.array. BGR frame, as read by OpenCV

        OUTPUTS:
        - detections: dict. For each prompt, a tuple (boxes, scores):
            boxes: np.array of shape (N, 4), in xyxy pixel coordinates
            scores: np.array of shape (N,)
        '''

        import torch
        with SAM3_LOCK: # The SAM3 model is shared by all camera threads: run it for one thread at a time
            image_inputs = self.processor(images=cv2.cvtColor(image, cv2.COLOR_BGR2RGB), return_tensors='pt').to(self.torch_device)
            sizes = image_inputs['original_sizes'].tolist()
            detections = {}
            with torch.inference_mode():
                vision_embeds = self.model.get_vision_features(pixel_values=image_inputs['pixel_values'].to(self.model.dtype)) # Computed once and shared by all prompts: it takes most of the time
                for prompt, text_inputs in self.text_inputs.items():
                    outputs = self.model(vision_embeds=vision_embeds, **text_inputs)
                    result = self.processor.post_process_object_detection(outputs, threshold=SCORE_THRESHOLD, target_sizes=sizes)[0]
                    detections[prompt] = (result['boxes'].float().cpu().numpy(), result['scores'].float().cpu().numpy())
        return detections


def detect_and_track(video_path, detector, det_frequency=1):
    '''
    Detect objects with SAM3 every det_frequency frames, keep their IDs across frames,
    and fill the frames in between by linear interpolation.

    INPUTS:
    - video_path: str or Path. Path to the video
    - detector: Sam3Detector
    - det_frequency: int. Run SAM3 every N frames (1: every frame, most accurate but slowest). The last frame is always detected

    OUTPUTS:
    - tracks: dict. For each prompt, a tuple (boxes, scores):
        boxes: np.array of shape (F, M, 2, 2). For each of the F frames and M object IDs, the top-left and bottom-right box corners. NaN when unknown
        scores: np.array of shape (F, M). SAM3 scores, only on the frames where SAM3 ran
    '''

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f'Could not open the video {video_path}.')
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    detected, prev_corners = {}, {}
    for f in tqdm(range(frame_count), desc=f'SAM3 object detection on {Path(video_path).name}'):
        if f % det_frequency and f != frame_count - 1:
            cap.grab() # Skip the frame without decoding it
            continue
        success, frame = cap.read()
        if not success:
            break
        for prompt, (boxes, scores) in detector(frame).items():
            corners = boxes.reshape(-1, 2, 2) # Each box as two points, the keypoint layout that sort_people_sports2d expects
            prev = prev_corners.get(prompt, corners)
            # Centroids rather than bboxes: with det_frequency > 1, a small fast object (eg a ball) may not overlap its previous box anymore, while its center is still the closest one
            prev_corners[prompt], corners, corner_scores = sort_people_sports2d(prev, corners, scores=np.repeat(scores[:, None], 2, axis=1), match_by='centroid')
            frames = detected.setdefault(prompt, {})
            if len(corners):
                frames[f] = (corners, corner_scores[:, 0])
    cap.release()

    tracks = {}
    for prompt, frames in detected.items():
        n_objects = max((len(c) for c, _ in frames.values()), default=0)
        boxes = np.full((frame_count, n_objects, 2, 2), np.nan)
        scores = np.full((frame_count, n_objects), np.nan)
        for f, (c, s) in frames.items():
            boxes[f, :len(c)] = c
            scores[f, :len(s)] = s
        coords = pd.DataFrame(boxes.reshape(frame_count, -1)).apply(interpolate_zeros_nans, axis=0, args=[det_frequency - 1, 'linear']) # Only fills the frames SAM3 skipped, not the gaps where it missed the object
        tracks[prompt] = (coords.to_numpy().reshape(boxes.shape), scores)
    return tracks


def sam3_object_detection_func(**args):
    '''
    Draw the SAM3 boxes of each prompt on every frame of a video, to check detection quality.
    Takes arguments as a dictionary.

    INPUTS:
    - input_video: str. Path to the input video
    - prompts: list of str. Objects to detect, eg ['ball', 'racket']
    - output_video: str. Path to the output video (default: <input_video>_sam3.mp4, next to the input)
    - det_frequency: int. Run SAM3 every N frames and interpolate the boxes in between (default: 1, every frame)
    - device: str. 'auto', 'cuda', 'rocm', 'mps', or 'cpu' (default: 'auto')
    - precision: str. 'float32' or 'bfloat16' (default: 'float32')

    OUTPUTS:
    - Video with the tracked boxes, one color per object ID, with the ID written next to each box
    '''

    if not logging.getLogger().hasHandlers():
        logging.basicConfig(level=logging.INFO, format='%(message)s')

    input_video = Path(args.get('input_video'))
    output_video = args.get('output_video') or input_video.with_name(f'{input_video.stem}_sam3.mp4')
    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise FileNotFoundError(f'Could not open the video {input_video}.')
    detector = Sam3Detector(args.get('prompts'), device=args.get('device', 'auto'), precision=args.get('precision', 'float32'))
    tracks = detect_and_track(input_video, detector, args.get('det_frequency', 1))

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)

    for f in range(frame_count):
        success, frame = cap.read()
        if not success:
            break
        for boxes, _ in tracks.values():
            frame = draw_bounding_box(frame, boxes[f, :, :, 0], boxes[f, :, :, 1], colors=colors, fontSize=2, thickness=thickness)
        writer.write(frame)

    cap.release()
    writer.release()
    logging.info(f'Video with SAM3 boxes saved to {output_video}.')


def main():
    parser = argparse.ArgumentParser(description='Draw SAM3 object boxes on a video, to check detection quality.')
    parser.add_argument('-i', '--input_video', required=True, help='Path to the input video (string).')
    parser.add_argument('--prompts', nargs='+', required=True, help='Objects to detect (strings), eg --prompts ball "red cone".')
    parser.add_argument('-o', '--output_video', default=None, help='Path to the output video (string). Defaults to "<input_video>_sam3.mp4".')
    parser.add_argument('--det_frequency', type=int, default=1, help='Run SAM3 every N frames and interpolate the boxes in between (int, default: 1). 1 is the most accurate but the slowest.')
    parser.add_argument('--device', default='auto', help="Device if you don't want it to be determined automatically ('cuda', 'mps', 'cpu', ...).")
    parser.add_argument('--precision', default='float32', choices=['float32', 'bfloat16'], help='Model precision (string, default: float32). bfloat16 uses half the memory and is faster on GPUs that support it.')
    args = vars(parser.parse_args())

    sam3_object_detection_func(**args)


if __name__ == '__main__':
    main()
