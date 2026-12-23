<#
.SYNOPSIS
  Windows publisher for the RTSP LAN tests: MediaMTX + one ffmpeg (-re -c copy) per stream.

.DESCRIPTION
  Same streams and manifest as tools/rtsp_publish.sh, without needing bash.
    Suite "lan"     : vn0..vn3 (VNTraffic.mp4) + gram0..gram3 (GRAM_M30_HD_c1..c4.mp4)
    Suite "lan_tag" : vntag0..vntag3 (VNTraffic_tag.mp4) + gramtag0..3 (GRAM_M30_HD_c1..c4_tag.mp4 if present)
    Suite "single"  : stream0..N-1 from -Video
  Writes publish_manifest.json (start time of each stream, fps, frames) for tools/rtsp_e2e_latency.py.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File tools\rtsp_publish.ps1 -Suite lan_tag -DataRoot D:\emo\Vehicle_Tracking_MOT `
      -MediaMtx C:\tools\mediamtx\mediamtx.exe -Ffmpeg C:\tools\ffmpeg\bin\ffmpeg.exe
#>
param(
  [ValidateSet("lan", "lan_tag", "single")] [string]$Suite = "lan",
  [string]$DataRoot = "$HOME\emo\Vehicle_Tracking_MOT",
  [string]$Video = "",
  [int]$Streams = 4,
  [double]$Stagger = 0.233,
  [int]$Port = 8554,
  [int]$Loop = -1,
  [ValidateSet("tcp", "udp")] [string]$Transport = "tcp",
  [string]$Manifest = "$PWD\publish_manifest.json",
  [string]$MediaMtx = "mediamtx.exe",
  [string]$Ffmpeg = "ffmpeg.exe",
  [string]$Ffprobe = "ffprobe.exe"
)
$ErrorActionPreference = "Stop"
$videos = Join-Path $DataRoot "videos"
$procs = New-Object System.Collections.Generic.List[System.Diagnostics.Process]
$entries = [ordered]@{}

function Get-Epoch { [double]([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()) / 1000.0 }

function Get-VideoInfo([string]$file) {
  $fps = 30.0; $frames = 0
  try {
    $out = & $Ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=r_frame_rate,nb_read_packets -of csv=p=0 $file 2>$null | Select-Object -First 1
    if ($out) {
      $parts = $out.Split(",")
      $r = $parts[0].Split("/")
      if ($r.Length -eq 2 -and [double]$r[1] -ne 0) { $fps = [double]$r[0] / [double]$r[1] } else { $fps = [double]$r[0] }
      $frames = [int]$parts[1]
    }
  } catch { }
  return @{ fps = $fps; frames = $frames }
}

function Start-Stream([string]$name, [string]$file) {
  if (-not (Test-Path $file)) { throw "video not found: $file" }
  $info = Get-VideoInfo $file
  $url = "rtsp://127.0.0.1:$Port/$name"
  $t = Get-Epoch
  $ffArgs = @("-nostdin", "-loglevel", "warning", "-re", "-stream_loop", "$Loop", "-i", "`"$file`"",
              "-c", "copy", "-an", "-f", "rtsp", "-rtsp_transport", $Transport, $url)
  $p = Start-Process -FilePath $Ffmpeg -ArgumentList $ffArgs -NoNewWindow -PassThru
  $procs.Add($p)
  $entries[$name] = [ordered]@{ start_epoch_s = $t; file = (Split-Path $file -Leaf); fps = $info.fps; frames = $info.frames; loop = $Loop }
  Write-Host ("[rtsp_publish] {0} -> rtsp://<PC_IP>:{1}/{0}  ({2}, {3} frames @ {4:g} fps, pid {5})" -f $name, $Port, (Split-Path $file -Leaf), $info.frames, $info.fps, $p.Id)
}

function Start-Set([string]$prefix, [string[]]$files) {
  for ($i = 0; $i -lt $files.Count; $i++) {
    Start-Stream "$prefix$i" $files[$i]
    if ($i -lt $files.Count - 1) { Start-Sleep -Milliseconds ([int]($Stagger * 1000)) }
  }
}

function Get-GramClip([int]$i, [string]$suffix) {
  $f = Join-Path $videos ("GRAM_M30_HD_c{0}{1}.mp4" -f $i, $suffix)
  if (-not (Test-Path $f)) { $f = Join-Path $videos ("GRAM_M30_HD{0}.mp4" -f $suffix) }
  return $f
}

$cfg = Join-Path $env:TEMP ("mediamtx_emo_{0}.yml" -f $PID)
@"
logLevel: warn
rtspAddress: :$Port
rtspTransports: [tcp, udp]
paths:
  all_others:
"@ | Set-Content -Path $cfg -Encoding ascii

try {
  $mtx = Start-Process -FilePath $MediaMtx -ArgumentList "`"$cfg`"" -NoNewWindow -PassThru
  $procs.Add($mtx)
  Start-Sleep -Seconds 1
  if ($mtx.HasExited) { throw "MediaMTX failed to start on port $Port" }
  $ips = (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue | Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" }).IPAddress -join ", "
  Write-Host "[rtsp_publish] MediaMTX on port $Port (pid $($mtx.Id)); this PC's IPv4: $ips"

  switch ($Suite) {
    "lan" {
      $vn = Join-Path $videos "VNTraffic.mp4"
      Start-Set "vn" @($vn, $vn, $vn, $vn)
      Start-Set "gram" @((Get-GramClip 1 ""), (Get-GramClip 2 ""), (Get-GramClip 3 ""), (Get-GramClip 4 ""))
    }
    "lan_tag" {
      $vn = Join-Path $videos "VNTraffic_tag.mp4"
      Start-Set "vntag" @($vn, $vn, $vn, $vn)
      if (Test-Path (Get-GramClip 1 "_tag")) {
        Start-Set "gramtag" @((Get-GramClip 1 "_tag"), (Get-GramClip 2 "_tag"), (Get-GramClip 3 "_tag"), (Get-GramClip 4 "_tag"))
      }
    }
    "single" {
      if (-not $Video) { $Video = Join-Path $videos "VNTraffic.mp4" }
      Start-Set "stream" (@($Video) * $Streams)
    }
  }

  $doc = [ordered]@{ publisher_host = $env:COMPUTERNAME; rtsp_port = $Port; transport = $Transport;
                     written_epoch_s = (Get-Epoch); streams = $entries }
  $doc | ConvertTo-Json -Depth 5 | Set-Content -Path $Manifest -Encoding utf8
  Write-Host "[rtsp_publish] manifest -> $Manifest"
  Write-Host "[rtsp_publish] All streams active. Press Ctrl+C to stop."
  while ($true) {
    Start-Sleep -Seconds 1
    if ($mtx.HasExited) { throw "MediaMTX exited" }
  }
} finally {
  foreach ($p in $procs) { if ($p -and -not $p.HasExited) { try { $p.Kill() } catch { } } }
  Remove-Item $cfg -ErrorAction SilentlyContinue
}
