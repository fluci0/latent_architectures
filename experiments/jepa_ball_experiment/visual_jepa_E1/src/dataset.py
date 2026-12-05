#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Video-only JEPA inputs
CSV states are read ONLY for probe labels and checks, not to train
"""

import csv
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset

FIELDS = ('x_m','y_m','z_m','vx_m_s','vy_m_s','vz_m_s')

# List of episodes in the dataset
def list_episodes(root, limit = None):
    dirs = sorted(p for p in Path(root).glob('episode_*') if p.is_dir())
    dirs = [p for p in dirs if all((p / f).exists() for f in ('video.mp4', 'frame_times_s.npy', 'states.csv'))]
    return dirs[:limit] if limit else dirs

def split_episodes(episodes, seed, train_frac, val_frac, test_frac):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(episodes))
    ntrain = int(len(order) * train_frac)
    nval = int(len(order) * val_frac)
    if not np.isclose(train_frac + val_frac + test_frac, 1):
        raise ValueError("Split fractions must sum to one")
    return [[episodes[i] for i in idx] for idx in (order[:ntrain], order[ntrain:ntrain + nval], order[ntrain + nval:])]

def load_labels(folder, frame_times):
    with (folder/'states.csv').open(newline = '') as f:
        
        # Reading rows of states.csv file and extracting data
        rows = list(csv.DictReader(f))
        times = np.array([float(row['time_s']) for row in rows])
        values = np.array([[float(row[k]) for k in FIELDS] for row in rows], dtype = np.float32)
        
        # Temporal alingement
        # Physical states frequency: 120 Hz
        # Video Frames frequency: 30 Hz
        if not len(times) or not np.all(np.diff(times) > 0):
            raise ValueError(f"Invalid state timestamps: {folder}")
        idx = np.searchsorted(times, frame_times) # Index insertion
        idx = np.clip(idx, 0, len(times) - 1) # Avoid indexes out of array limits
        prev = np.maximum(idx - 1, 0) #Previous physical state to index (idx)
        idx = np.where(abs(times[prev] - frame_times) < abs(times[idx] - frame_times), prev, idx) # candidate selection of nearest index
        error = np.max(abs(times[idx] - frame_times))
        
        #Check timestamps alingement
        if error > 1e-5:
            raise ValueError(f'Frame/state timestamps misaligned in {folder}: {error:.6f}s')
        return values[idx]

class VideoWindowDataset(Dataset):
    def __init__(self, episodes, context, future, stride, window_step, image_size, max_windows = None):
        self.episodes = list(episodes)
        self.context = context
        self.future = future
        self.stride = stride
        self.window_step = window_step
        self.image_size = image_size
        self.times = []
        self.labels = []
        self.index = []
        span = (context + future - 1) * stride + 1
        
        for epi, folder in enumerate(self.episodes):
            
            #frame times
            ts = np.load(folder / 'frame_times_s.npy')
            
            # Error message if frame times are not increasing
            if not np.all(np.diff(ts) > 0): 
                raise ValueError(f'Non-increasing frame times: {folder}')
                
            # Values: 'x_m','y_m','z_m','vx_m_s','vy_m_s','vz_m_s'    
            labels = load_labels(folder, ts)
            
            # Starts window
            self.times.append(ts) 
            self.labels.append(labels)
            starts = list(range(0, len(ts) - span + 1, window_step))
            
            if max_windows: 
                starts = starts[:max_windows]
            self.index.extend((epi, start) for start in starts)
            
        # Error message if no valid windows
        if not self.index: 
            raise ValueError('No valid windows. Check video lengths and parameters.')
        self._last_epi = None
        self._decoder = None

    def _get_decoder(self, epi):
        # Lazy initialization: each DataLoader worker owns its decoder.
        if self._last_epi != epi:
            from torchcodec.decoders import VideoDecoder
            path = self.episodes[epi] / 'video.mp4'
            decoder = VideoDecoder(str(path), device='cpu',
                                   dimension_order='NCHW', num_ffmpeg_threads=1)
            if len(decoder) != len(self.times[epi]):
                raise ValueError(f'Frame count mismatch: {path}')
            self._decoder = decoder
            self._last_epi = epi
        return self._decoder

    def __len__(self): 
        return len(self.index)
    
    def __getitem__(self, i):
        epi, start = self.index[i]
        cidx = start + np.arange(self.context) * self.stride
        fidx = start + (self.context + np.arange(self.future)) * self.stride
        indices = np.concatenate([cidx, fidx])
        frames = self._get_decoder(epi).get_frames_at(indices=indices.tolist()).data
        if tuple(frames.shape[1:]) != (3, self.image_size, self.image_size):
            raise ValueError(f'Unexpected frame shape: {frames.shape}')
        frames = frames.float().div_(255)
        context = frames[:self.context]
        future = frames[self.context:]
        label = torch.from_numpy(self.labels[epi][cidx[-1]].copy())
        return context, future, label

