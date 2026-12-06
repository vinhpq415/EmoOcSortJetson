# Benchmark tracker theo k (live tracks & thời gian skip)

| k | live_tracks mean | live_tracks max | skip mean (ms) | skip p95 (ms) | update mean (ms) | update p95 (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 386.93 | 477 | 15.753 | 20.076 | 54.971 | 75.075 |
| 3 | 360.98 | 468 | 14.205 | 19.832 | 52.475 | 78.568 |
| 4 | 341.27 | 471 | 13.220 | 19.615 | 49.531 | 81.382 |
| 5 | 316.50 | 473 | 12.163 | 19.181 | 47.560 | 89.936 |
| 6 | 292.02 | 460 | 11.098 | 17.964 | 43.733 | 72.093 |

**Kết luận:** Bác giả thuyết "k lớn → nhiều track sống hơn": live_tracks mean ở k=2 là 386.93 so với 292.02 ở k=6 (chênh lệch -94.90).
