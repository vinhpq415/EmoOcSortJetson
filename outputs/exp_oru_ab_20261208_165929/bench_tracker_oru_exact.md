# Benchmark tracker theo k (live tracks & thời gian skip)

| k | live_tracks mean | live_tracks max | skip mean (ms) | skip p95 (ms) | update mean (ms) | update p95 (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 410.19 | 483 | 17.867 | 21.119 | 56.405 | 73.474 |
| 2 | 386.93 | 477 | 16.139 | 20.575 | 55.779 | 76.504 |
| 3 | 360.98 | 468 | 14.695 | 20.603 | 53.677 | 80.574 |
| 4 | 341.27 | 471 | 13.701 | 20.461 | 50.792 | 83.617 |
| 5 | 316.50 | 473 | 12.571 | 20.030 | 48.487 | 91.558 |
| 6 | 292.02 | 460 | 11.492 | 18.580 | 44.925 | 71.577 |

**Kết luận:** Bác giả thuyết "k lớn → nhiều track sống hơn": live_tracks mean ở k=1 là 410.19 so với 292.02 ở k=6 (chênh lệch -118.17).
