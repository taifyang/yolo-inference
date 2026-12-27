'''
Author: taifyang 
Date: 2024-06-12 22:23:07
LastEditTime: 2026-08-23 09:56:42
Description: YOLO algorithm interface class
'''


import os
import cv2
import time
import math
import backends
    

'''
description: YOLO algorithm interface class
'''
class YOLO:  
    '''
    description:    construction method
    param {*} self  instance of class
    return {*}
    '''    
    def __init__(self) -> None:
        super().__init__()
        self.class_num = 80		            
        self.score_threshold = 0.25      	
        self.iou_threshold = 0.45        	
        self.confidence_threshold = 0.25	
        self.inputs_shape = (640, 640)   
        self.threads_num = 24	

    '''
    description:    task map
    param {*} self  instance of class
    return {*}      algorithm class instance
    '''    
    def task_map(self):
        backend_names = ["ONNXRuntime", "OpenCV", "OpenVINO", "PyTorch", "TensorRT"]
        task_names = ["Classify", "Detect", "Segment", "Pose", "OBB", "Depth", "Semantic"]
        mapping = {}
        for bk in backend_names:
            try:
                mod = getattr(backends, bk)
                mapping[bk] = {t: getattr(mod, f"YOLO_{bk}_{t}") for t in task_names}
            except (AttributeError, ImportError):
                continue
        return mapping
    
    '''
    description:                inference interface
    param {*} self              instance of class
    param {str} input_path      input path
    param {str} output_path     output path
    param {bool} save_result    save result
    param {bool} show_result    show result
    return {*}
    '''    
    def infer(self, input_path:str, output_path:str, save_result:bool, show_result:bool) -> None:
        assert os.path.exists(input_path), 'input not exists!'
        self.render_result = save_result or show_result
        if input_path.lower().endswith(('.bmp', '.jpg', '.png')):
            self.image = cv2.imread(input_path)
            self.result = self.image.copy()
        
            #warm up
            for i in range(10):
                self.pre_process()
                self.process()
                self.post_process()
            
            start = time.perf_counter()
            for i in range(1000):
                self.pre_process()
                self.process()
                self.post_process()
            end = time.perf_counter()
            print('avg cost run on 1000 times:', end-start, 'ms')  
            
            if save_result and output_path!='':
                cv2.imwrite(output_path, self.result)
            if show_result:
                cv2.imshow('result', self.result)
                cv2.waitKey(0)
        elif input_path.lower().endswith('.mp4'):
            cap = cv2.VideoCapture(input_path)
            if not cap.isOpened():
                cap.release()
                raise RuntimeError(f'cannot open video: {input_path}')
            wri = None
            frames = 0
            start = time.perf_counter()
            try:
                if save_result and output_path != '':
                    output_dir = os.path.dirname(output_path)
                    if output_dir:
                        os.makedirs(output_dir, exist_ok=True)
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    if not math.isfinite(fps) or fps <= 0:
                        fps = 30.0
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    wri = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
                    if not wri.isOpened():
                        wri.release()
                        wri = None
                        raise RuntimeError(f'cannot open video writer: {output_path}')
                while True:
                    ret, self.image  = cap.read()
                    if not ret:
                        break
                    self.result = self.image.copy()
                    self.pre_process()
                    self.process()
                    self.post_process()
                    if show_result:
                        cv2.imshow('result', self.result)
                        cv2.waitKey(1)
                    if wri is not None:
                        wri.write(self.result)
                    frames += 1
            finally:
                end = time.perf_counter()
                cap.release()
                if wri is not None:
                    wri.release()
            print('total cost:', (end-start) * 1000, 'ms, avg cost:', (end-start) * 1000 / max(frames, 1), 'ms')
