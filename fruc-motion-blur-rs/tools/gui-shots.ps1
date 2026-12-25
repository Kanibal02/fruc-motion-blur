<#
.SYNOPSIS
  Runs a self-test script of the GUI on the secondary monitor and screenshots its window
  with PrintWindow whenever the app logs "SHOT <name>".

.DESCRIPTION
  Never touches the user's input or screen: the app is started with
  FMB_GUI_POS (physical pixels on the secondary monitor, left of the primary one) and opens
  without activation; nothing is clicked or typed from outside (the self-test drives the UI
  through egui's raw input); screenshots use PrintWindow(PW_RENDERFULLCONTENT), never screen
  capture. Every 200 ms the window rectangle is checked: if any part of it is at x >= 0
  (the primary monitor), or the window became the foreground window, the process is killed
  by its id at once. Settings and the log go to a fresh scratch folder (FMB_CONFIG_DIR).
  Only the process this script started is ever stopped, and only by its id.

  Needs a build with the selftest feature:
    cargo build -p fmb-gui --profile fast --features selftest

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File tools\gui-shots.ps1 -Script shots
  powershell -NoProfile -ExecutionPolicy Bypass -File tools\gui-shots.ps1 -Script shots -Renderer cpu
  powershell ... -Script real -Files C:\path\clip.mp4 -FfmpegDir C:\path\ffmpeg\bin
  powershell ... -Script none -Exe target\release\fruc-motion-blur.exe   (release build: one
      screenshot after 6 s, idle CPU over 10 s and the working set, then closed by its id)

  settings.json is seeded with the start-up update check turned off, so no run asks GitHub.
#>
param(
    [string]$Script = "shots",
    [ValidateSet("auto", "gpu", "cpu")][string]$Renderer = "auto",
    [string]$Exe = "",
    [string]$OutDir = "",
    [string]$ConfigRoot = "",
    [string]$Pos = "-2500,60",
    [int]$TimeoutSec = 120,
    [string]$Prefix = "",
    [string]$Files = "",
    [string]$FfmpegDir = ""
)

$ErrorActionPreference = "Stop"
$wsRoot = Split-Path -Parent $PSScriptRoot
if (-not $Exe) { $Exe = Join-Path $wsRoot "target\fast\fruc-motion-blur.exe" }
if (-not $OutDir) { $OutDir = Join-Path $wsRoot "compare\ui" }
if (-not $ConfigRoot) { $ConfigRoot = Join-Path $wsRoot "target\gui-shots" }
if (-not $Prefix) { $Prefix = "$Script-$Renderer" }
if (-not (Test-Path $Exe)) { throw "no exe at $Exe (build with --features selftest)" }

Add-Type -ReferencedAssemblies System.Drawing -TypeDefinition @"
using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;

public static class FmbShots {
    [StructLayout(LayoutKind.Sequential)]
    public struct RECT { public int Left, Top, Right, Bottom; }
    delegate bool EnumProc(IntPtr hwnd, IntPtr lParam);
    [DllImport("user32.dll")] static extern bool EnumWindows(EnumProc cb, IntPtr lParam);
    [DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr hwnd, out uint pid);
    [DllImport("user32.dll")] static extern bool IsWindowVisible(IntPtr hwnd);
    [DllImport("user32.dll")] public static extern bool IsZoomed(IntPtr hwnd);
    [DllImport("user32.dll")] static extern IntPtr GetWindow(IntPtr hwnd, uint cmd);
    [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr hwnd, out RECT r);
    [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] static extern bool PrintWindow(IntPtr hwnd, IntPtr hdc, uint flags);
    [DllImport("user32.dll")] static extern IntPtr SetProcessDpiAwarenessContext(IntPtr value);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern int GetClassNameW(IntPtr hwnd, System.Text.StringBuilder s, int n);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern int GetWindowTextW(IntPtr hwnd, System.Text.StringBuilder s, int n);
    [DllImport("user32.dll")] static extern IntPtr GetWindowLongPtrW(IntPtr hwnd, int index);

    public static string Describe(IntPtr hwnd) {
        var c = new System.Text.StringBuilder(256); GetClassNameW(hwnd, c, 256);
        var t = new System.Text.StringBuilder(256); GetWindowTextW(hwnd, t, 256);
        long style = GetWindowLongPtrW(hwnd, -16).ToInt64();
        long ex = GetWindowLongPtrW(hwnd, -20).ToInt64();
        return string.Format("class '{0}' title '{1}' style 0x{2:x} exstyle 0x{3:x}", c, t, style, ex);
    }

    // Physical pixels for every window, whatever its monitor's scale.
    public static void DpiAware() { SetProcessDpiAwarenessContext(new IntPtr(-4)); }

    // Visible top-level windows (no owner) of the process. winit's own message window
    // ("Winit Thread Event Target": a 16x16 layered, click-through, never-painted tool
    // window) is not a window anyone sees and is skipped; anything else counts.
    public static IntPtr[] WindowsOf(uint pid) {
        var found = new List<IntPtr>();
        EnumWindows((h, l) => {
            uint p; GetWindowThreadProcessId(h, out p);
            if (p == pid && IsWindowVisible(h) && GetWindow(h, 4) == IntPtr.Zero && !IsWinitTarget(h)) found.Add(h);
            return true;
        }, IntPtr.Zero);
        return found.ToArray();
    }

    static bool IsWinitTarget(IntPtr hwnd) {
        var c = new System.Text.StringBuilder(256); GetClassNameW(hwnd, c, 256);
        long ex = GetWindowLongPtrW(hwnd, -20).ToInt64();
        const long hidden = 0x80000 | 0x20 | 0x80; // WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW
        return c.ToString() == "Winit Thread Event Target" && (ex & hidden) == hidden;
    }

    public static uint ForegroundPid() {
        uint p; GetWindowThreadProcessId(GetForegroundWindow(), out p); return p;
    }

    public static bool Shoot(IntPtr hwnd, string path) {
        RECT r; GetWindowRect(hwnd, out r);
        int w = r.Right - r.Left, h = r.Bottom - r.Top;
        if (w <= 0 || h <= 0) return false;
        using (var bmp = new Bitmap(w, h, PixelFormat.Format32bppArgb)) {
            using (var g = Graphics.FromImage(bmp)) {
                IntPtr hdc = g.GetHdc();
                bool ok = PrintWindow(hwnd, hdc, 2); // PW_RENDERFULLCONTENT
                g.ReleaseHdc(hdc);
                if (!ok) return false;
            }
            bmp.Save(path, ImageFormat.Png);
        }
        return true;
    }
}
"@
[FmbShots]::DpiAware()

New-Item -ItemType Directory -Force $OutDir | Out-Null
$cfgDir = Join-Path $ConfigRoot $Prefix
if (Test-Path $cfgDir) { Remove-Item -Recurse -Force $cfgDir }
New-Item -ItemType Directory -Force $cfgDir | Out-Null
$seed = '{"version":2,"settings":{},"ui":{"update":{"check_on_startup":false,"last_check":0,"skipped_version":""}}}'
[System.IO.File]::WriteAllText((Join-Path $cfgDir "settings.json"), $seed)
$logFile = Join-Path $cfgDir "fruc-motion-blur.log"

$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = $Exe
$psi.UseShellExecute = $false
$psi.WorkingDirectory = $cfgDir
$psi.EnvironmentVariables["FMB_CONFIG_DIR"] = $cfgDir
$psi.EnvironmentVariables["FMB_GUI_POS"] = $Pos
if ($Script -ne "none") { $psi.EnvironmentVariables["FMB_SELFTEST"] = $Script }
if ($Files) { $psi.EnvironmentVariables["FMB_SELFTEST_FILES"] = $Files }
if ($FfmpegDir) { $psi.EnvironmentVariables["FMB_FFMPEG_DIR"] = $FfmpegDir }
$psi.EnvironmentVariables["FMB_GUI_FORCE_RENDERER"] = $Renderer
$psi.EnvironmentVariables["FMB_NO_WARM"] = "1"
# The update script talks to the app's own fake GitHub on 127.0.0.1, never to github.com.
if ($Script -eq "update") { $psi.EnvironmentVariables["FMB_UPDATE_TEST"] = "installed" }
$proc = [System.Diagnostics.Process]::Start($psi)
$appPid = [uint32]$proc.Id
Write-Output "started pid $appPid ($Script, renderer $Renderer, config $cfgDir)"

function Stop-App([string]$why) {
    Write-Output "KILL pid ${appPid}: $why"
    try { Stop-Process -Id $appPid -Force -ErrorAction Stop } catch {}
}

$seen = @{}
$shots = @()
$deadline = (Get-Date).AddSeconds($TimeoutSec)
$failed = $false
$started = Get-Date
$measured = $false
while (-not $proc.HasExited) {
    if ((Get-Date) -gt $deadline) { Stop-App "timed out after $TimeoutSec s"; $failed = $true; break }
    $wins = [FmbShots]::WindowsOf($appPid)
    $bad = $null
    foreach ($w in $wins) {
        $rc = New-Object FmbShots+RECT
        [void][FmbShots]::GetWindowRect($w, [ref]$rc)
        # (a maximised window overhangs its monitor by its frame, which Windows does not draw there)
        $over = if ([FmbShots]::IsZoomed($w)) { 12 } else { 0 }
        if ($rc.Right -gt $over -or $rc.Left -lt (-2560 - $over)) { $bad = "window at $($rc.Left),$($rc.Top)-$($rc.Right),$($rc.Bottom) ($([FmbShots]::Describe($w))) is not entirely on the secondary monitor" }
    }
    if ([FmbShots]::ForegroundPid() -eq $appPid) { $bad = "the window became the foreground window" }
    if ($bad) { Stop-App $bad; $failed = $true; break }

    if ($Script -eq "none" -and -not $measured -and ((Get-Date) - $started).TotalSeconds -ge 6) {
        $measured = $true
        if ($wins.Count -ge 1) {
            $png = Join-Path $OutDir "$Prefix-window.png"
            if ([FmbShots]::Shoot($wins[0], $png)) { $shots += $png; Write-Output "SHOT $png" }
            $rc = New-Object FmbShots+RECT
            [void][FmbShots]::GetWindowRect($wins[0], [ref]$rc)
            Write-Output "window rect: $($rc.Left),$($rc.Top)-$($rc.Right),$($rc.Bottom); exstyle: $([FmbShots]::Describe($wins[0]))"
        } else { Write-Output "no window to shoot" }
        $proc.Refresh(); $cpu0 = $proc.TotalProcessorTime; $t0 = Get-Date
        $tick = 0
        while ($tick -lt 50 -and -not $proc.HasExited) {
            Start-Sleep -Milliseconds 200; $tick++
            if ([FmbShots]::ForegroundPid() -eq $appPid) { Stop-App "the window became the foreground window"; $failed = $true; break }
        }
        if (-not $proc.HasExited) {
            $proc.Refresh()
            $secs = ((Get-Date) - $t0).TotalSeconds
            $pct = ($proc.TotalProcessorTime - $cpu0).TotalSeconds / $secs / [Environment]::ProcessorCount * 100
            $cpuMs = ($proc.TotalProcessorTime - $cpu0).TotalMilliseconds
            Write-Output ("idle CPU over {0:N1} s: {1:N0} ms CPU time = {2:N3} % of the machine; working set {3:N1} MB, private {4:N1} MB" -f $secs, $cpuMs, $pct, ($proc.WorkingSet64 / 1MB), ($proc.PrivateMemorySize64 / 1MB))
        }
        Stop-App "measurement done"
        break
    }

    if (Test-Path $logFile) {
        $lines = Get-Content -LiteralPath $logFile -Encoding UTF8 -ErrorAction SilentlyContinue
        foreach ($line in $lines) {
            if ($line -match "SHOT (\S+)" -and -not $seen.ContainsKey($Matches[1])) {
                $name = $Matches[1]
                $seen[$name] = $true
                if ($wins.Count -lt 1) { Write-Output "no window for SHOT $name"; continue }
                $png = Join-Path $OutDir "$Prefix-$name.png"
                if ([FmbShots]::Shoot($wins[0], $png)) { $shots += $png; Write-Output "SHOT $png" }
                else { Write-Output "PrintWindow failed for $name" }
            }
        }
    }
    Start-Sleep -Milliseconds 200
}
if (-not $proc.HasExited) {
    if (-not $proc.WaitForExit(8000)) { Stop-App "still running after the script"; $failed = $true }
}
Write-Output "exit code: $($proc.ExitCode)"
$failLines = 0
$okLines = 0
if (Test-Path $logFile) {
    Get-Content -LiteralPath $logFile -Encoding UTF8 | Where-Object { $_ -match "SELFTEST FAIL|CHECK ok|selftest_done|panic|renderer in use" } | ForEach-Object {
        Write-Output "log: $_"
        if ($_ -match "SELFTEST FAIL|panic") { $failLines++ }
        if ($_ -match "CHECK ok") { $okLines++ }
    }
}
# A failing check must fail the run: the app exits 3 after any SELFTEST FAIL, and the log is
# checked too in case the app never got that far. `none` is ended by the harness (killed).
if ($failLines -gt 0) { Write-Output "FAIL: $failLines failing line(s) in the log"; $failed = $true }
if ($Script -ne "none" -and $proc.HasExited -and $proc.ExitCode -ne 0) { Write-Output "FAIL: exit code $($proc.ExitCode)"; $failed = $true }
Write-Output ("RESULT: {0} ({1} CHECK ok, {2} failing)" -f $(if ($failed) { "FAIL" } else { "PASS" }), $okLines, $failLines)
if ($failed) { exit 1 }
