import numpy as np
import cv2 as cv

def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description='PyTorch Classification Training')

    parser.add_argument('--file', default=None, type=str, help='path to file')

    args = parser.parse_args()
    return args




def spike_to_color(spikes, on=(162, 249, 84), off=(255, 139, 237)):
    
    # Make color array
    W, H, _ = spikes.shape
    color = np.zeros(shape=(W, H, 3))

    # Filter ON/OFF events
    color[spikes[:,:,0] > 0] = on
    color[spikes[:,:,1] > 0] = off 

    return color / 255.

args = parse_args()

with np.load(args.file) as f: x = f['x']

_, _, C, T = x.shape


idx = 0
while True:

    spikes = x[:,:,:, idx]
    if C == 2: cv.imshow("Window", spike_to_color(spikes))
    else: cv.imshow("Window", spikes)

    idx = ((idx + 1) % T)
    
    if cv.waitKey(30) & 0xFF == ord('q'): break

cv.destroyAllWindows()






