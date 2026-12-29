# Troubleshooting

Each item is something to try. Check the overlay after every change.

| Problem | Try |
| --- | --- |
| Text finds nothing or the wrong object | A shorter, common word. Or a box or click. |
| Mask takes part of the background | A `--point X,Y,0` on that part, or a tight `--box`. |
| Only part of the object is masked | One more `--point X,Y` on the missed part. |
| Image looks black in a viewer (16 bit) | `flowseg` stretches the contrast by itself. Judge the image in the overlay. |
| Mask drifts or is lost in a sequence | Split the sequence, or restart on a clear frame with `--start-frame` and a new prompt. Check which frames were written. |
| Frames in the wrong order | Use zero padded file names, for example 0001.png. |
| Out of memory | A smaller `--model`, or a shorter sequence. |
| Weights do not download | The machine needs access to huggingface.co. Tell the user. A model folder copied from another computer also works: give its path with `--model`. |
| PIV vectors appear in the wrong area | The polarity is reversed. Export again with or without `--invert`. |
