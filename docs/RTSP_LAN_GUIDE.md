# Hướng dẫn kiểm thử RTSP qua dây Ethernet / USB-Ethernet

Nhánh: `feat/rtsp-lan-validation` (tách từ `main` @ `64e3139`).

Tài liệu này hướng dẫn chạy hệ thống 4 luồng (YOLOv5x TensorRT + OC-SORT + EMO) với **4 luồng RTSP thật đi qua cáp mạng**, từ một máy phát (PC) sang Jetson Orin AGX. Kèm theo là các công cụ để đo những thứ mà bộ đo Stage 3 hiện chưa đo được:

- **Frame mất trên đường truyền**: phân biệt với frame rơi do hệ thống xử lý không kịp.
- **HOTA khi đi qua RTSP**: chấm điểm đúng frame dù có mất gói.
- **Độ trễ đầu-cuối**: từ lúc máy phát gửi frame đến lúc Jetson có kết quả.
- **Tự kết nối lại** khi rút dây hoặc khi máy phát khởi động lại.

---

## 1. Mục tiêu

| # | Câu hỏi | Bước đo |
|---|---|---|
| 1 | 4 luồng RTSP qua cáp có giữ được rơi ≤ 1%, p95 ≤ 100 ms như khi đọc file (`gst_file`)? | R1 |
| 2 | Cổng Ethernet onboard và adapter USB-Ethernet có khác nhau không? | R2 |
| 3 | Bộ đệm jitter (`--rtsp_latency`) và giao thức (TCP/UDP) nên đặt thế nào? | R3 |
| 4 | Hệ thống chịu được mạng xấu (trễ, jitter, mất gói, giới hạn băng thông) đến mức nào? | R4 |
| 5 | Rút dây hoặc khởi động lại máy phát thì hệ thống có tự hồi phục không? | R5 |
| 6 | Một Jetson nhận được tối đa bao nhiêu luồng RTSP? | R6 |
| 7 | HOTA qua RTSP có bằng HOTA khi đọc file không? | R7 |

## 2. Sơ đồ kết nối

```text
 PC (máy phát)                                   Jetson Orin AGX (máy nhận)
 ┌──────────────────────────────┐   cáp Cat5e/6   ┌────────────────────────────────────┐
 │ MediaMTX :8554               │ ─────────────── │ rtspsrc → NVDEC → VIC resize       │
 │ ffmpeg -re -c copy  × 4..8   │  192.168.50.0/24 │ → YOLOv5x TRT → OC-SORT (proc1)    │
 │ (VNTraffic_tag.mp4 ...)      │                  │ → kết quả + đo đạc                 │
 │ 192.168.50.1                 │                  │ 192.168.50.2                       │
 └──────────────────────────────┘                  └────────────────────────────────────┘
        Phương án A: cổng Ethernet onboard của Jetson
        Phương án B: adapter USB 3.0 Gigabit (RTL8153 / AX88179) ở phía Jetson hoặc PC
```

- Nối thẳng PC với Jetson không cần cáp chéo, vì card mạng tự đảo chân (auto-MDIX).
- Có thể đi qua switch (phương án C); khi đó ghi rõ trong `LINK=switch`.
- **Băng thông cần:** VNTraffic khoảng 3.4 Mbit/s mỗi luồng. 4 luồng khoảng 14 Mbit/s, 8 luồng dưới 40 Mbit/s. Liên kết 100 Mbit/s đã đủ, nên khác biệt giữa các phương án nằm ở **jitter và CPU**, không ở băng thông.

## 3. Phần mềm cần có

| Máy | Phần mềm | Ghi chú |
|---|---|---|
| PC phát (Windows) | `mediamtx.exe`, `ffmpeg.exe`, `ffprobe.exe` | Tải bản Windows, đặt vào một thư mục và chỉ đường dẫn bằng tham số hoặc biến môi trường |
| PC phát (Linux) | `mediamtx`, `ffmpeg` | `tools/rtsp_publish.sh` |
| Jetson | repo nhánh này, engine TensorRT b1..b5, `iperf3`, `chrony`, `ethtool` | `sudo apt install iperf3 chrony ethtool` |
| Cả hai | dữ liệu `Vehicle_Tracking_MOT/videos/` gồm `VNTraffic.mp4`, `VNTraffic_tag.mp4` (mục 5), GRAM nếu dùng | Video phải **giống hệt nhau** trên hai máy |

## 4. Cấu hình mạng

### 4.1 Địa chỉ IP tĩnh

Dùng một mạng riêng, không gateway, để không ảnh hưởng mạng Internet đang dùng.

**Jetson** (thay `eth0` bằng tên card; adapter USB thường có tên `enx<MAC>`, xem bằng `ip link`):

```bash
sudo nmcli con add type ethernet ifname eth0 con-name rtsp-link \
  ipv4.method manual ipv4.addresses 192.168.50.2/24 ipv6.method ignore
sudo nmcli con up rtsp-link
ethtool eth0 | grep -E "Speed|Duplex|Link detected"     # cần 1000Mb/s, Full, yes
```

**Windows** (PowerShell chạy quyền Administrator, thay `"Ethernet 2"` bằng tên card, xem bằng `Get-NetAdapter`):

```powershell
New-NetIPAddress -InterfaceAlias "Ethernet 2" -IPAddress 192.168.50.1 -PrefixLength 24
New-NetFirewallRule -DisplayName "RTSP 8554" -Direction Inbound -Protocol TCP -LocalPort 8554 -Action Allow
New-NetFirewallRule -DisplayName "RTSP RTP UDP" -Direction Inbound -Protocol UDP -LocalPort 8000-8001 -Action Allow
```

### 4.2 Tắt tiết kiệm điện cho card mạng

- **Windows:** Device Manager → card mạng → Power Management → bỏ chọn "Allow the computer to turn off this device to save power". Với adapter USB, tắt thêm "USB selective suspend" trong Power Options.
- **Jetson** (adapter USB): `echo on | sudo tee /sys/bus/usb/devices/<bus-port>/power/control`. Xem đường dẫn bằng `lsusb -t` và `udevadm info -q path -n /dev/bus/usb/...`.

### 4.3 Kiểm tra liên kết (bước R0)

```bash
# Jetson
ping -c 100 -i 0.2 192.168.50.1 | tail -2           # RTT trung bình / tối đa
iperf3 -c 192.168.50.1 -t 30                        # TCP: thông lượng (PC chạy: iperf3 -s)
iperf3 -c 192.168.50.1 -u -b 50M -t 30              # UDP: jitter, tỉ lệ mất gói
```

Lưu kết quả vào `outputs/<phase>/link_check_<LINK>.txt`. Liên kết đạt khi: TCP ≥ 900 Mbit/s (Gigabit) hoặc ≥ 90 Mbit/s (100M), UDP 50 Mbit/s mất < 0.1%, RTT max < 2 ms.

### 4.4 Đồng bộ đồng hồ (chỉ cần cho độ trễ đầu-cuối)

Cho Jetson làm máy chủ thời gian và PC đồng bộ theo. Trên cáp thẳng, sai số thường đạt khoảng 1–5 ms.

```bash
# Jetson: /etc/chrony/chrony.conf thêm hai dòng rồi khởi động lại chrony
#   allow 192.168.50.0/24
#   local stratum 8
sudo systemctl restart chrony
```

```powershell
# Windows (Administrator)
w32tm /config /manualpeerlist:192.168.50.2 /syncfromflags:manual /update
Restart-Service w32time; w32tm /resync
w32tm /stripchart /computer:192.168.50.2 /samples:10 /dataonly   # ghi lại độ lệch trước và sau mỗi đợt đo
```

Sau khi đồng bộ, đặt `CLOCK_OFFSET_MS=0` và ghi độ lệch đo được vào ghi chú đợt đo. Nếu không đồng bộ được, vẫn so sánh được **chênh lệch** độ trễ giữa các kịch bản mạng (mục 9.3).

## 5. Video có mã vạch đánh số frame

`tools/make_tagged_video.py` vẽ một mã vạch nhỏ ở góc trên bên trái mỗi frame (`emo_ocsort/frame_tag.py`):
- 2 hàng × 22 ô đen trắng, mã hoá 20 bit chỉ số frame và 20 bit bù để tự kiểm tra;
- ô rộng khoảng 1/80 chiều ngang ảnh (24 px ở 1920, 8 px sau khi thu về 640).

Phía nhận đọc mã vạch nên biết chính xác frame nào đã đến, kể cả sau khi bị thu nhỏ bởi `--source_hw`. Mã vạch bị hỏng (do mất gói, vỡ hình) sẽ bị **từ chối** chứ không đọc nhầm, và được đếm vào `frame_tag_failures`.

Mã hoá lại với cấu hình hợp cho RTSP: H.264, không B-frame, cứ 1 giây một keyframe (IDR), `crf 18`.

```bash
# Trên Jetson (có dữ liệu và ffmpeg)
python3 tools/make_tagged_video.py --seq VNTraffic --register --verify_hw 360 640
# GRAM nếu dùng (mỗi clip một lệnh)
for i in 1 2 3 4; do python3 tools/make_tagged_video.py --seq GRAM_M30_HD_c$i --register --verify_hw 384 640; done
```

- Tạo ra `videos/VNTraffic_tag.mp4` và `videos/VNTraffic_tag.tag.json` (kết quả kiểm tra phải có `mismatches: 0`).
- `--register` thêm sequence `VNTraffic_tag` vào `sequences.json` và chép GT sang `trackeval/gt/.../VNTraffic_tag/`.
- **Chép đúng file `VNTraffic_tag.mp4` này sang PC phát.** Không mã hoá lại trên PC, để hai máy dùng cùng một file.

Mã vạch che một góc nhỏ ảnh. Vì vậy khi so HOTA, so RTSP với `gst_file` **trên cùng video có mã vạch** (R7), không so với kết quả cũ của `VNTraffic`.

## 6. Máy phát

Cả hai script đều ghi `publish_manifest.json`, chứa thời điểm bắt đầu phát, fps và số frame của từng luồng. File này dùng để tính độ trễ đầu-cuối.

**Windows (PowerShell):**

```powershell
cd D:\Lab\Project\emo-ocsort-jetson
powershell -ExecutionPolicy Bypass -File tools\rtsp_publish.ps1 -Suite lan_tag `
  -DataRoot D:\Lab\Project\Datasets\Vehicle_Tracking_MOT `
  -MediaMtx C:\tools\mediamtx\mediamtx.exe -Ffmpeg C:\tools\ffmpeg\bin\ffmpeg.exe -Ffprobe C:\tools\ffmpeg\bin\ffprobe.exe
# phát một lần rồi dừng (cho R7): thêm -Loop 0
```

**Linux hoặc Git Bash trên Windows:**

```bash
EMO_DATA_ROOT=/d/Lab/Project/Datasets/Vehicle_Tracking_MOT \
MEDIAMTX_BIN=/c/tools/mediamtx/mediamtx.exe FFMPEG_BIN=/c/tools/ffmpeg/bin/ffmpeg.exe \
FFPROBE_BIN=/c/tools/ffmpeg/bin/ffprobe.exe RTSP_ADVERTISE_IP=192.168.50.1 \
bash tools/rtsp_publish.sh --suite lan_tag 0.233 8554
# phát một lần: RTSP_LOOP=0 ...
```

| Suite | Đường dẫn RTSP | Dùng cho |
|---|---|---|
| `lan` | `vn0..vn3`, `gram0..gram3` | Bộ đo Stage 3 gốc (không mã vạch) |
| `lan_tag` | `vntag0..vntag3`, `gramtag0..gramtag3` (nếu có file) | R1–R7 có đếm frame mất trên mạng và độ trễ đầu-cuối |

Kiểm tra từ Jetson: `ffprobe -rtsp_transport tcp rtsp://192.168.50.1:8554/vntag0`.

## 7. Các tuỳ chọn mới của `tools/run_multi.py`

Tất cả mặc định **tắt**, nên các lệnh cũ chạy y như trước.

| Tuỳ chọn | Ý nghĩa |
|---|---|
| `--rtsp_timeout_ms 2000` | Đặt `tcp-timeout`/`timeout` cho `rtspsrc`: mất dây thì `read()` trả lỗi sau 2 s thay vì treo khoảng 20 s |
| `--rtsp_drop_on_latency 1` | Bỏ gói đến muộn hơn bộ đệm jitter (giữ độ trễ có giới hạn) |
| `--rtsp_reconnect 1` | Thử kết nối lại khi mất luồng (chờ 0.25 → 0.5 → 1 → 2 s). Lần kết nối đầu được thử trong `--rtsp_connect_timeout_s` (mặc định 30 s); trong lúc chạy được thử trong `--rtsp_reconnect_timeout_s` (mặc định 60 s), quá thời gian đó thì riêng luồng đó dừng, các luồng khác chạy tiếp |
| `--frame_tag 1` | Lấy chỉ số frame từ mã vạch. Khoảng trống giữa các chỉ số = frame mất trước khi tới Jetson (`frames_network_missing`) |
| `--frame_tag_mode relative` | Frame đầu nhận được = 0 (chạy live, video lặp) |
| `--frame_tag_mode absolute` | Chỉ số = số frame trong file; dừng sau 1 vòng phát; **cho phép chấm TrackEval** (R7) |
| `--frame_tag_period N` | Số frame mỗi vòng lặp (mặc định lấy từ `sequences.json`) |
| `--rtsp_arrivals 1` | Ghi `rtsp_arrivals_s<i>.csv` (mặc định bật khi `--frame_tag 1`) |

Kết quả thêm vào `summary.json`:
- `frames_network_missing`, `frame_tag_failures`;
- `rtsp_reconnects`, `rtsp_outage_max_s`, `rtsp_reconnect_gave_up_streams`;
- chi tiết từng luồng trong `source_stats[i]`: `outages`, `open_attempts`, `frame_tag_*`.

`config.json` có thêm mục `rtsp`, `rtsp_urls`, `link_label`, `net_profile`.

Với `--source rtsp`, TrackEval chỉ chạy khi có `--frame_tag 1 --frame_tag_mode absolute`. Trường hợp khác chỉ số frame không gắn với GT nên được bỏ qua và in lý do.

## 8. Ma trận đo

Mọi lệnh chạy trên Jetson, trong thư mục repo, sau khi máy phát đã chạy suite tương ứng. Tên thí nghiệm tự có hậu tố loại kết nối, kịch bản mạng, giao thức và `_tag`.

### R1 — Chuẩn qua cổng onboard (chưa có mã vạch, so với Stage 3 gốc)

```bash
# PC: suite lan
RTSP_HOST=192.168.50.1 LINK=onboard PHASE=rtsp_lan_r1 bash tools/jetson_phase11_stage3_lan_rtsp.sh
```

### R1t — Như R1 nhưng có mã vạch, đếm frame mất trên mạng và độ trễ đầu-cuối

```bash
# PC: suite lan_tag (lặp vô hạn). Chép publish_manifest.json từ PC sang Jetson, ví dụ ~/emo/publish_manifest.json
RTSP_HOST=192.168.50.1 LINK=onboard FRAME_TAG=1 RTSP_TIMEOUT_MS=2000 RTSP_RECONNECT=1 \
PUBLISH_MANIFEST=~/emo/publish_manifest.json CLOCK_OFFSET_MS=0 RUN_GRAM=0 \
PHASE=rtsp_lan_r1 bash tools/jetson_phase11_stage3_lan_rtsp.sh
```

### R2 — Adapter USB-Ethernet

Chuyển cáp sang adapter USB, đặt lại IP (mục 4.1) và chạy lại R0 (iperf3). Sau đó chạy lại R1t với `LINK=usb` (adapter ở Jetson) hoặc `LINK=usbpc` (adapter ở PC). So sánh bằng bảng tổng hợp cùng phase.

### R3 — Bộ đệm jitter và giao thức

```bash
for proto in tcp udp; do for lat in 0 50 150 300; do
  RTSP_HOST=192.168.50.1 LINK=onboard FRAME_TAG=1 RTSP_TIMEOUT_MS=2000 RTSP_RECONNECT=1 \
  RTSP_PROTOCOL=$proto RTSP_LATENCY=$lat KS=2 RUN_GRAM=0 RUN_LONG=0 \
  PUBLISH_MANIFEST=~/emo/publish_manifest.json PHASE=rtsp_lan_r3 bash tools/jetson_phase11_stage3_lan_rtsp.sh
done; done
```

UDP cần mở cổng UDP trên tường lửa Windows (mục 4.1).

### R4 — Mạng xấu (giả lập trên chiều nhận của Jetson)

```bash
for prof in delay20 delay100 loss05 loss2 burst rate20 wifi; do
  RTSP_HOST=192.168.50.1 LINK=onboard NET_IFACE=eth0 NET_PROFILE=$prof FRAME_TAG=1 \
  RTSP_TIMEOUT_MS=2000 RTSP_RECONNECT=1 KS=2 RUN_GRAM=0 RUN_LONG=0 \
  PUBLISH_MANIFEST=~/emo/publish_manifest.json PHASE=rtsp_lan_r4 bash tools/jetson_phase11_stage3_lan_rtsp.sh
done
sudo bash tools/netem_ingress.sh eth0 clear      # chắc chắn đã gỡ giả lập
```

Có thể chạy cả với `RTSP_PROTOCOL=udp` để thấy khác biệt: TCP chậm lại khi mất gói, UDP vỡ hình.

### R5 — Độ bền: rút dây, khởi động lại máy phát

```bash
RTSP_HOST=192.168.50.1 LINK=onboard FRAME_TAG=1 RTSP_TIMEOUT_MS=2000 RTSP_RECONNECT=1 \
KS=2 DURATION_S=300 RUN_GRAM=0 RUN_LONG=0 PHASE=rtsp_lan_r5 bash tools/jetson_phase11_stage3_lan_rtsp.sh
```

Trong 5 phút chạy, làm lần lượt và ghi giờ từng thao tác:
1. phút 1: rút cáp 5 s rồi cắm lại;
2. phút 2: rút cáp 30 s;
3. phút 3: dừng máy phát (Ctrl+C) 10 s rồi chạy lại;
4. phút 4: (nếu được) tắt một luồng bằng cách dừng riêng tiến trình ffmpeg của `vntag2`.

Đọc kết quả trong `summary.json`: `rtsp_reconnects`, `rtsp_outage_max_s`, `source_stats[i].outages` (thời điểm mất và có lại tín hiệu), `frames_network_missing`, `orphan_tracker_processes_after_close`.

### R6 — Sức chứa

Máy phát `lan_tag` có 8 luồng (`vntag0..3`, `gramtag0..3`). Dùng `--rtsp_urls` để chạy 5–8 luồng:

```bash
python3 tools/run_multi.py --phase rtsp_lan_r6 --exp RTSP6_k2_onboard_tag --mode realtime --source rtsp \
  --rtsp_urls rtsp://192.168.50.1:8554/vntag0 rtsp://192.168.50.1:8554/vntag1 rtsp://192.168.50.1:8554/vntag2 \
              rtsp://192.168.50.1:8554/vntag3 rtsp://192.168.50.1:8554/gramtag0 rtsp://192.168.50.1:8554/gramtag1 \
  --seqs VNTraffic_tag VNTraffic_tag VNTraffic_tag VNTraffic_tag GRAM_M30_HD_c1_tag GRAM_M30_HD_c2_tag \
  --streams 6 --policy periodic_est --k 2 --source_hw 0 0 --rtsp_latency 150 --rtsp_timeout_ms 2000 \
  --rtsp_reconnect 1 --frame_tag 1 --duration_s 120 --sysmon 1 --skip_eval
```

`--frame_tag` cần các sequence có cùng thông số mã vạch (mặc định giống nhau). Engine TensorRT phải có batch tới số luồng, hoặc dựa vào cơ chế tách batch.

### R7 — HOTA qua RTSP so với đọc file

```bash
RTSP_HOST=192.168.50.1 LINK=onboard KS="1 2" bash tools/jetson_rtsp_accuracy.sh
```

Với mỗi k, script chạy:
1. **REF:** `gst_file` trên `VNTraffic_tag`.
2. **RTSP:** `--frame_tag_mode absolute`, máy nhận khởi động trước và chờ.

Khi thấy dòng "waiting for publisher", bật máy phát **phát một lần** (`-Loop 0` hoặc `RTSP_LOOP=0`); xong mỗi lượt thì dừng máy phát và bật lại cho lượt sau. Kết quả nằm ở `outputs/rtsp_accuracy/accuracy_compare.md`.

## 9. Đọc kết quả

### 9.1 Bảng tổng hợp

```bash
python3 tools/summarize_phase11_stage3_lan_rtsp.py --dir outputs/<phase>
```

Bảng thứ nhất giữ nguyên như Stage 3. Bảng thứ hai (khi có `LINK`, `FRAME_TAG` hoặc `RTSP_RECONNECT`) có thêm:
- loại kết nối, kịch bản mạng, giao thức và bộ đệm;
- **frame mất trên mạng**, số mã vạch lỗi;
- số lần kết nối lại và thời gian mất tín hiệu dài nhất;
- **độ trễ đầu-cuối** (đến Jetson p95; có kết quả mean/p95).

### 9.2 Ba loại frame "không được xử lý"

| Loại | Nguồn số liệu | Nguyên nhân |
|---|---|---|
| Mất trước khi tới chương trình | `frames_network_missing` (cần `--frame_tag 1`) | Gói tin mất trên mạng, bộ đệm jitter bỏ, máy phát chậm, **hoặc bị bỏ ngay trong GStreamer** (`appsink drop=true max-buffers=1` bỏ frame cũ khi bộ giải mã nhả dồn nhiều frame, ví dụ video có B-frame). Không có mã vạch thì loại này **không được đếm** |
| Mất khi đứt kết nối | `source_stats[i].outages[].frames_est` | Rút dây, máy phát dừng |
| Rơi do xử lý | `frames_processing_dropped` | Hệ thống không kịp xử lý (như các phase trước) |

### 9.3 Độ trễ đầu-cuối

`tools/rtsp_e2e_latency.py` (tự chạy trong bộ đo khi có `PUBLISH_MANIFEST`) ghi `e2e_latency.json` gồm:
- **arrival e2e:** từ lúc máy phát gửi đến lúc frame ra khỏi bộ giải mã trên Jetson. Gồm truyền mạng, bộ đệm jitter, giải mã và resize.
- **result e2e:** arrival e2e cộng độ trễ xử lý của frame đó (cần `--sysmon 1` để có `frame_events.jsonl`).

**Giới hạn:** thời điểm gửi được ước lượng từ lúc khởi động ffmpeg cộng `n / fps`. Khởi động ffmpeg thêm một độ lệch cố định (thường vài chục đến vài trăm ms). Có hai cách xử lý:
- đo độ lệch một lần trên mạng sạch: `python3 tools/rtsp_e2e_latency.py --exp_dir ... --manifest ... --calibrate`, rồi trừ bằng `--bias_ms`;
- chỉ so **chênh lệch** giữa các kịch bản trong cùng một phiên phát (độ lệch triệt tiêu nhau).

Mỗi lần khởi động lại máy phát cần chép lại `publish_manifest.json` mới.

## 10. Tiêu chí đạt

| Kịch bản | Tiêu chí |
|---|---|
| Mạng sạch (R1, R2) | Rơi do xử lý ≤ 1%; mất trên mạng = 0; mã vạch lỗi = 0; p95 hệ thống ≤ 60 ms; result e2e p95 ≤ 250 ms (gồm bộ đệm 150 ms); thông lượng ổn định khoảng 120 FPS |
| USB so với onboard | p95 và tỉ lệ rơi kém không quá 10%; CPU nhân cao nhất tăng không quá 5 điểm phần trăm |
| Bộ đệm (R3) | Chọn giá trị nhỏ nhất mà mất trên mạng = 0 ở mạng sạch |
| Mạng xấu (R4) | TCP + mất gói 0.5%: tổng frame không xử lý ≤ 2%; ghi lại mức suy giảm các kịch bản khác |
| Độ bền (R5) | Kết nối lại ≤ 3 s sau khi cắm dây hoặc bật lại máy phát; luồng khác không bị ảnh hưởng; 0 tiến trình mồ côi |
| HOTA (R7) | Lệch ≤ 0.5 so với REF khi mạng sạch |

## 11. Xử lý sự cố

| Hiện tượng | Kiểm tra |
|---|---|
| `failed to open video capture source` ngay lúc đầu | Máy phát đã chạy chưa? `ffprobe rtsp://...` từ Jetson; tường lửa Windows (TCP 8554); dùng `--rtsp_reconnect 1` để chờ máy phát |
| Rút dây nhưng chương trình treo khoảng 20 s | Thiếu `--rtsp_timeout_ms 2000` |
| `frame_tag_failures` lớn | Dùng nhầm video không có mã vạch (`vn*` thay vì `vntag*`), hoặc mạng mất gói (xem hình) |
| `frames_network_missing` > 0 trên mạng sạch | Tăng `--rtsp_latency`; kiểm tra iperf3 UDP; tắt tiết kiệm điện card mạng; thử TCP |
| UDP không nhận được hình | Mở UDP 8000–8001 trên Windows; MediaMTX cần `rtspTransports: [tcp, udp]` (script đã đặt) |
| e2e âm hoặc vô lý | Đồng hồ chưa đồng bộ; `publish_manifest.json` cũ (máy phát đã khởi động lại); sai dấu `CLOCK_OFFSET_MS` |
| `netem` lỗi `Cannot find device ifb0` | `sudo modprobe ifb numifbs=1`; kiểm tra kernel có `sch_netem` |
| HOTA R7 thấp bất thường | Máy phát đã chạy trước khi máy nhận kết nối (mất các frame đầu); xem `source_stats[i].min_frame_idx` phải bằng 0 |

## 12. Danh sách thay đổi trên nhánh

| File | Thay đổi |
|---|---|
| `emo_ocsort/frame_tag.py` (mới) | Vẽ và đọc mã vạch; `TagIndexer` (relative/absolute, phát hiện vòng lặp, xử lý mã vạch lỗi) |
| `emo_ocsort/sources.py` | `build_rtsp_pipeline(timeout_ms, drop_on_latency)`; `ReconnectPolicy`; `ThreadedCaptureSource(reconnect, frame_indexer, record_arrivals)`; thống kê mới. Mặc định không đổi |
| `tools/run_multi.py` | Các tuỳ chọn ở mục 7; ghi `rtsp_arrivals_s<i>.csv`; mục `rtsp` trong `config.json`; chặn TrackEval khi chỉ số RTSP không gắn GT |
| `tools/make_tagged_video.py` (mới) | Tạo video có mã vạch, kiểm tra, đăng ký sequence và GT |
| `tools/rtsp_publish.sh` | Suite `lan_tag`, manifest, chạy được trên Git Bash Windows, `RTSP_LOOP` |
| `tools/rtsp_publish.ps1` (mới) | Máy phát cho Windows PowerShell |
| `tools/netem_ingress.sh` (mới) | Giả lập mạng xấu trên chiều nhận (ifb + netem) |
| `tools/rtsp_e2e_latency.py` (mới) | Độ trễ đầu-cuối từ manifest và file arrivals |
| `tools/jetson_phase11_stage3_lan_rtsp.sh` | Biến `LINK`, `NET_IFACE`, `FRAME_TAG`, `RTSP_TIMEOUT_MS`, `RTSP_RECONNECT`, `PUBLISH_MANIFEST`, `CLOCK_OFFSET_MS`, `RUN_SYSMON` |
| `tools/jetson_rtsp_accuracy.sh` (mới) | R7: HOTA qua RTSP so với `gst_file` |
| `tools/summarize_phase11_stage3_lan_rtsp.py` | Bảng mạng (mất trên mạng, kết nối lại, e2e) |
| `tests/test_rtsp_lan.py` (mới) | 19 test: mã vạch (resize, nén JPEG, lỗi), indexer, timeout pipeline, reconnect, đếm frame mất, e2e |

**Đã kiểm tra trên PC (Windows, không GPU):**
- 19/19 test mới đạt;
- mã vạch đọc đúng 120/120 frame VNTraffic thật sau khi nén mp4v và thu về 640×360;
- cú pháp các script bash và PowerShell hợp lệ;
- các test cũ còn lỗi trên Windows (sysmon `/proc`, GStreamer, một test phụ thuộc thời gian) cũng lỗi y hệt trên `main`.

**Chưa chạy trên Jetson thật:** RTSP qua cáp, NVDEC, netem và độ trễ đầu-cuối cần chạy theo mục 8.
