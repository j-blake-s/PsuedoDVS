import numpy as np
import os

def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description='PyTorch Classification Training')

    parser.add_argument('--read', default=None, type=str, help='path to read directory')
    parser.add_argument('--write', default=None, type=str, help='path to write directory')
    parser.add_argument('-t', '--threshold', default=0.035, type=int, help='threshold for brightness difference')

    args = parser.parse_args()
    return args


# How to read a input file
def read(file):
    with np.load(file) as f:
        data = f['x']
        label = f['y']
    return data, label

# How to write an output file
def write(file, data, label): 
    np.savez_compressed(file, x=data, y=label)

# Convert grayscale images to dvs-like output
def gray_to_dvs(prev, cur, t=0.035):
    
    # Make output array
    W, H = cur.shape
    out = np.zeros(shape=(W, H, 2), dtype=bool)
    
    # Frame Intensity Difference
    diff = cur - prev

    # Thresholding
    events = np.where(np.abs(diff) < (t * 255.), 0, diff)

    # Filter ON/OFF events
    out[events > 0, 0] = True
    out[events < 0, 1] = True

    return out

# Converts video to dvs-like output
def convert(video, threshold=0.05):
    W, H, C, T = video.shape

    # Make output array
    dvs = np.zeros(shape=(W, H, 2, T-1))

    # Gray Scale
    if C != 1: gray = video.mean(2)
    else: gray = np.squeeze(video, axis=2)
    
    # Convert
    for i in range(T-1): 
        dvs[:,:,:,i] = gray_to_dvs(gray[:,:,i], gray[:,:,i+1], t=threshold) 

    return dvs


if __name__ == "__main__":
    args = parse_args()
    read_files = os.listdir(args.read)
    write_files = [f"{fn[:-7]}dvs.npz" for fn in read_files]
    for r,w in zip(read_files, write_files):
        rgb_data, label = read(os.path.join(args.read,r)) 
        dvs_data = convert(rgb_data, threshold=args.threshold)
        write(os.path.join(args.write, w), dvs_data, label)
