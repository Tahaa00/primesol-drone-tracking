# Your result file

For every video, your program writes **one text file**. It looks like the ground truth
(`gt/gt.txt`), with one change: instead of the three `1,1,1` at the end, you write
**two times**: when your program got the frame, and when it had the answer for it.

## File name and place

Save the file as **`detection.txt`** in the folder of the video you ran it on, next to
`video.mp4`:

```
final_test_sample_2_PXL_20261113_155046638_easy/
    video.mp4
    detection.txt      <- your result for this video
```

## One line = one drone in one frame

```
frame,id,left,top,width,height,time_got_frame,time_answer
```

Example:

```
12,1,732.55,0.00,67.98,31.63,1763740800.412,1763740800.447
```

| number            | meaning                                                              |
|-------------------|----------------------------------------------------------------------|
| `12`              | **frame** number. The first frame of the video is frame **1**        |
| `1`               | **id**: your number for this drone (1, 2, ...). The same drone should keep the same number. If you only detect and do not track, write 1 |
| `732.55`          | **left**: distance from the left edge of the picture, in pixels      |
| `0.00`            | **top**: distance from the top edge of the picture, in pixels        |
| `67.98`           | **width** of the box in pixels                                       |
| `31.63`           | **height** of the box in pixels                                      |
| `1763740800.412`  | **time_got_frame**: the moment your program got this frame           |
| `1763740800.447`  | **time_answer**: the moment your program had the answer for this frame |

Here the answer took 1763740800.447 - 1763740800.412 = 0.035 seconds = **35 ms**.

## The times

- Write the time as a **Unix timestamp in seconds, with decimals** (at least 3, so we get
  milliseconds). In Python that is `time.time()`, in C++ for example
  `std::chrono::system_clock`.
- **time_got_frame**: right after your program has the picture of the frame (for example
  right after reading it from the video).
- **time_answer**: right after your program knows where the drones are in this frame,
  before writing the line.
- Use the same clock for both times.

In Python:

```python
import time

time_got_frame = time.time()        # e.g. 1763740800.412
# ... find the drones ...
time_answer = time.time()           # e.g. 1763740800.447

out.write(f"{frame},{id},{left:.2f},{top:.2f},{width:.2f},{height:.2f},"
          f"{time_got_frame:.3f},{time_answer:.3f}\n")
```

## Frames with two drones or no drone

**Two drones** in one frame: two lines, with the same frame number and the same two times.

```
12,1,732.55,0.00,67.98,31.63,1763740800.412,1763740800.447
12,2,410.00,220.50,40.20,22.10,1763740800.412,1763740800.447
```

**No drone** found: still write **one line** for the frame, so we know your times. Use
id `-1` and zeros for the box:

```
13,-1,0,0,0,0,1763740800.448,1763740800.481
```

So **every frame of the video has at least one line**.

## Example: a few frames

```
1,1,700.10,310.00,52.00,30.50,1763740800.001,1763740800.040
2,1,702.40,309.20,52.30,30.10,1763740800.041,1763740800.075
3,-1,0,0,0,0,1763740800.076,1763740800.109
4,1,706.90,308.00,51.80,30.40,1763740800.110,1763740800.146
4,2,1210.00,505.50,38.00,21.00,1763740800.110,1763740800.146
```

## Careful

1. **Frame numbers start at 1**, not at 0. Count 1, 2, 3 ... as you read the frames, and
   do not skip or repeat frames.
2. **Boxes are in pixels of the full 1920 x 1080 picture.** If your model works on a
   smaller picture, scale the boxes back before you write them.
3. `left` and `top` are the **top-left corner** of the box, not the centre.
4. Numbers are separated by commas, no spaces, no header line.
