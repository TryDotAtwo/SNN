# Spiking Heidelberg Digits inputs

Use the official SHD train and test splits. Zenke Lab publishes the data under CC BY 4.0 with 700 spike channels and 20 spoken-digit classes. The test split includes two speakers absent from training. [Dataset specification](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/), [Cramer et al.](https://doi.org/10.1109/TNNLS.2020.3044364)

| Split | Samples | Archive | Publisher MD5 |
| --- | ---: | --- | --- |
| Train | 8,156 | [shd_train.h5.gz](https://zenkelab.org/datasets/shd/shd_train.h5.gz) | `d47c9825dee33347913e8ce0f2be08b0` |
| Test | 2,264 | [shd_test.h5.gz](https://zenkelab.org/datasets/shd/shd_test.h5.gz) | `3062a80ec0c5719404d5b02e166543b1` |

The publisher has an [MD5 manifest](https://zenkelab.org/datasets/md5sums.txt) for the compressed archives. Use the same input encoding for each architecture. Aggregating nearby channels lowers the training workload while retaining spike times at 14 ms resolution. A comparison under this encoding answers how the architectures perform on the compressed inputs. Comparing to published SHD results also requires accounting for the raw-input resolution and training protocol.

On Linux with a C++17 compiler and development headers for HDF5, run from the workspace root with both verified archives available:

```bash
printf '%s\n' \
  'd47c9825dee33347913e8ce0f2be08b0  shd_train.h5.gz' \
  '3062a80ec0c5719404d5b02e166543b1  shd_test.h5.gz' | md5sum -c -
c++ -std=c++17 -O3 training/shd/prepare_shd.cpp $(pkg-config --cflags --libs hdf5) -o prepare_shd
gzip -dc shd_train.h5.gz > shd_train.h5
gzip -dc shd_test.h5.gz > shd_test.h5
./prepare_shd train shd_train.h5 train.bin
./prepare_shd test shd_test.h5 test.bin
# Optional 140-band encoding, with the same 100 time bins.
./prepare_shd train shd_train.h5 train140.bin 140
./prepare_shd test shd_test.h5 test140.bin 140
```

For each paired time and channel entry in `/spikes/times` and `/spikes/units`, use tick `floor(time_seconds * 100 / 1.4)` for time in `[0, 1.4)`. By default, 70 bands use `floor(unit / 10)`. With the final argument `140`, the converter uses `floor(unit / 5)`. Each cell stores the event count, saturating at 255. The converter reports the number of input spikes, stored spikes, spikes outside the time window, and spikes lost to saturation. It keeps all samples in publisher order, including a sample with zero recorded spikes.

`SHDBIN01` begins with the eight ASCII magic bytes, then four little-endian `u32`s for samples, ticks, bands, and classes. The next `samples` bytes are the `u8` labels. The remaining `samples × ticks × bands` bytes are `u8` counts with bands varying fastest, then ticks, then samples.

A CPU run with MSVC 2022 and HDF5 1.14.6 matched both publisher MD5 values and verified the following 70-band outputs. Both splits had zero spikes outside the time window, zero spikes lost to saturation, and zero empty samples.

| Split | Spikes stored | Occupied bins | Largest count in one bin | Output bytes | Output SHA-256 |
| --- | ---: | ---: | ---: | ---: | --- |
| Train | 63,993,588 | 9,563,116 | 58 | 57,100,180 | `45ca9d7be149f88c3750481c5b7ccc192089c8331c4a68d114107d18a28c3abc` |
| Test | 18,631,462 | 2,820,080 | 53 | 15,850,288 | `14f89553f7a479da86912145502d01d7f9194fb2e2da99541fdba4c3384f7f46` |

The 140-band conversion preserved those same spike totals with no saturation. Omitting the argument reproduced both 70-band files byte for byte.

| Split | Occupied bins | Largest count in one bin | Output bytes | Output SHA-256 |
| --- | ---: | ---: | ---: | --- |
| Train | 15,378,669 | 31 | 114,192,180 | `35cd63a0252bc5d42f296f4b9d1b56776ea6b7a3b7539997f1c411b7fbe17123` |
| Test | 4,598,246 | 30 | 31,698,288 | `1fdf7a2777ceb82b0b6e00b36cd757fd3a3681dae94eaf1d7eeebe38070f5739` |
