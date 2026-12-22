# Đóng gói bài nộp nhom-<số>.zip theo Mục 7 của đề.
#   .\scripts\package_submission.ps1 -Nhom 5
#   .\scripts\package_submission.ps1 -Nhom 5 -Report docs\bao-cao\acl\bao-cao.pdf -Slides docs\bao-cao\slide\trinh-chieu.pdf
#   .\scripts\package_submission.ps1 -Nhom 5 -OutDir $env:TEMP\thu-dong-goi
#   .\scripts\package_submission.ps1 -Nhom 5 -IncludeUntracked      # kèm cả tệp mới chưa commit
# Nội dung: mọi tệp git đang theo dõi (mã nguồn, cấu hình, test, notebook, results/...), cộng thêm
# config.yaml/progress.csv/evals.csv + checkpoint cuối của các run nộp, JSON và video của evaluate.py
# (video bị .gitignore nên phải thêm tay), báo cáo PDF và slide nếu có.
# Tệp chưa commit KHÔNG được đóng gói (chỉ liệt kê để kiểm tra), trừ khi có -IncludeUntracked. Tài liệu riêng của
# nhóm trong $private không bao giờ được đóng gói, kể cả khi đã commit.
# Thiếu checkpoint/JSON/video bắt buộc -> dừng với lỗi; thiếu báo cáo/slide -> chỉ cảnh báo.
param(
    [Parameter(Mandatory = $true)][int]$Nhom,
    [string]$Report = "",
    [string]$Slides = "",
    [string]$OutDir = "dist",
    [switch]$IncludeUntracked
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem

# Thư mục riêng của nhóm, không nộp.
$private = @("docs/on-tap-van-dap/")

# Tệp bắt buộc ngoài mã nguồn (đường dẫn tương đối, dấu "/").
$required = @(
    # 1-1, run nộp (gamma = 0.9, 5M bước)
    "runs/1-1/run1/config.yaml", "runs/1-1/run1/progress.csv", "runs/1-1/run1/evals.csv",
    "runs/1-1/run1/checkpoints/step_005001216.pt",
    # 1-2, màn thưởng (transfer từ 1-1, 4M bước)
    "runs/1-2/transfer/config.yaml", "runs/1-2/transfer/progress.csv", "runs/1-2/transfer/evals.csv",
    "runs/1-2/transfer/checkpoints/step_004001792.pt",
    # thí nghiệm so sánh gamma = 0.99
    "runs/1-1/gamma099/config.yaml", "runs/1-1/gamma099/progress.csv", "runs/1-1/gamma099/evals.csv",
    "runs/1-1/gamma099/checkpoints/step_002002944.pt",
    # 5-1, màn ngoài danh sách (điểm thưởng; transfer từ 1-1, 4M bước)
    "runs/5-1/transfer/config.yaml", "runs/5-1/transfer/progress.csv", "runs/5-1/transfer/evals.csv",
    "runs/5-1/transfer/checkpoints/step_004001792.pt",
    # 4-4, màn ngoài danh sách thứ hai (điểm thưởng; transfer từ 1-1 + MazeCorridorGuide, 4M bước)
    "runs/4-4/v3_guide_from_1_1/config.yaml", "runs/4-4/v3_guide_from_1_1/progress.csv",
    "runs/4-4/v3_guide_from_1_1/evals.csv", "runs/4-4/v3_guide_from_1_1/checkpoints/step_004001792.pt",
    # đầu ra của evaluate.py (Mục 4)
    "results/man_1_1/ket-qua-1-1.json", "results/man_1_1/1-1.mp4",
    "results/man_1_2/ket-qua-1-2.json", "results/man_1_2/1-2.mp4",
    "results/man_5_1/ket-qua-5-1.json", "results/man_5_1/5-1.mp4",
    "results/man_4_4/ket-qua-4-4.json", "results/man_4_4/4-4.mp4",
    "results/thi_nghiem_gamma/ket-qua-gamma099.json"
)

$missing = @($required | Where-Object { -not (Test-Path -LiteralPath $_ -PathType Leaf) })
if ($missing.Count -gt 0) {
    Write-Host "Thiếu tệp bắt buộc, dừng đóng gói:" -ForegroundColor Red
    $missing | ForEach-Object { Write-Host "  - $_" -ForegroundColor Red }
    exit 1
}

# Tệp git đang theo dõi (giữ nguyên tên tiếng Việt: tắt quotepath, đọc UTF-8).
$prevEnc = [Console]::OutputEncoding
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$tracked = @(git -c core.quotepath=off ls-files)
$gitCode = $LASTEXITCODE
# tệp mới chưa commit và không bị .gitignore (vd. script/kết quả vừa tạo)
$untracked = @(git -c core.quotepath=off ls-files --others --exclude-standard)
[Console]::OutputEncoding = $prevEnc
if ($gitCode -ne 0) { Write-Host "Lệnh git ls-files lỗi (mã $gitCode)." -ForegroundColor Red; exit 1 }

function Test-Private($path) { foreach ($d in $private) { if ($path.StartsWith($d)) { return $true } }; return $false }
$tracked = @($tracked | Where-Object { -not (Test-Private $_) })
$untracked = @($untracked | Where-Object { -not (Test-Private $_) })

# Danh sách (đường dẫn trong zip -> tệp nguồn), không trùng lặp.
$entries = [ordered]@{}
if ($untracked.Count -gt 0) {
    if ($IncludeUntracked) {
        Write-Host "CẢNH BÁO: $($untracked.Count) tệp chưa commit cũng được đóng gói (đánh dấu ?)." -ForegroundColor Yellow
    } else {
        Write-Host "CẢNH BÁO: $($untracked.Count) tệp chưa commit KHÔNG được đóng gói (thêm -IncludeUntracked nếu cần):" -ForegroundColor Yellow
        $untracked | ForEach-Object { Write-Host "  - $_" -ForegroundColor Yellow }
        $untracked = @()
    }
}
foreach ($f in $tracked + $untracked + $required) {
    if ((Test-Path -LiteralPath $f -PathType Leaf) -and -not $entries.Contains($f)) { $entries[$f] = (Resolve-Path -LiteralPath $f).Path }
}
foreach ($pair in @(@("báo cáo PDF", $Report), @("tệp trình chiếu", $Slides))) {
    $label, $path = $pair
    if (-not $path) { Write-Host "CẢNH BÁO: chưa có $label (truyền -Report / -Slides)." -ForegroundColor Yellow; continue }
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { Write-Host "CẢNH BÁO: không thấy $label tại '$path', bỏ qua." -ForegroundColor Yellow; continue }
    $entries[(Split-Path -Leaf $path)] = (Resolve-Path -LiteralPath $path).Path
}

New-Item -ItemType Directory -Force $OutDir | Out-Null
$zipPath = Join-Path (Resolve-Path -LiteralPath $OutDir).Path "nhom-$Nhom.zip"
if (Test-Path -LiteralPath $zipPath) { Remove-Item -LiteralPath $zipPath -Force }
$prefix = "nhom-$Nhom/"

$zip = [System.IO.Compression.ZipFile]::Open($zipPath, [System.IO.Compression.ZipArchiveMode]::Create)
try {
    foreach ($k in $entries.Keys) {
        # checkpoint .pt vốn đã là zip, video/ảnh/PDF đã nén sẵn: lưu nguyên, không nén lại
        $level = if ($k -match '\.(pt|mp4|png|pdf|pptx)$') { "NoCompression" } else { "Optimal" }
        [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $entries[$k], $prefix + $k, $level) | Out-Null
    }
} finally { $zip.Dispose() }

Write-Host "== Danh sách tệp trong $(Split-Path -Leaf $zipPath):" -ForegroundColor Cyan
$total = 0L
foreach ($k in $entries.Keys) {
    $len = (Get-Item -LiteralPath $entries[$k]).Length
    $total += $len
    $mark = if ($required -contains $k) { "*" } elseif ($untracked -contains $k) { "?" } elseif ($tracked -notcontains $k) { "+" } else { " " }
    "{0} {1,12:N0}  {2}" -f $mark, $len, $k | Write-Host
}
$zipLen = (Get-Item -LiteralPath $zipPath).Length
Write-Host "(* = bắt buộc theo Mục 7, ? = chưa commit, + = báo cáo/slide thêm ngoài git)"
Write-Host ("== {0} tệp, tổng {1:N1} MB trước nén, zip {2:N1} MB: {3}" -f $entries.Count, ($total / 1MB), ($zipLen / 1MB), $zipPath) -ForegroundColor Green
