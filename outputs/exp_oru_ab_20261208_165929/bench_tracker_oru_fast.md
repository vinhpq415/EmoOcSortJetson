# Benchmark tracker theo k (live tracks & thời gian skip)

| k | live_tracks mean | live_tracks max | skip mean (ms) | skip p95 (ms) | update mean (ms) | update p95 (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 410.59 | 482 | 16.486 | 19.345 | 50.739 | 66.777 |
| 2 | 387.02 | 476 | 15.070 | 18.643 | 48.714 | 68.489 |
| 3 | 360.83 | 468 | 13.885 | 18.618 | 45.064 | 73.026 |
| 4 | 341.02 | 471 | 13.021 | 18.525 | 41.194 | 71.962 |
| 5 | 316.50 | 473 | 11.985 | 18.446 | 37.538 | 75.708 |
| 6 | 291.66 | 459 | 10.936 | 17.876 | 32.996 | 57.808 |

**Kết luận:** Bác giả thuyết "k lớn → nhiều track sống hơn": live_tracks mean ở k=1 là 410.59 so với 291.66 ở k=6 (chênh lệch -118.93).
