; Inno Setup 6 script for FRUC Motion Blur (the Rust app).
;
; Build it with packaging\build.ps1, which stages the files and passes:
;   AppVersion         the workspace version from Cargo.toml, e.g. 1.0.0 (also in the file name)
;   AppVersionNumeric  the same without a pre-release suffix, e.g. 1.0.0 (Windows version info)
;   RootDir            the Cargo workspace root (fruc-motion-blur-rs)
;   StageDir           the staged app folder (default: <RootDir>\target\package\FRUC Motion Blur)
;
; Updates: the app's update checker (crates\update) downloads FRUC-Motion-Blur-Setup-<version>.exe
; from the GitHub release and starts it with
;   /SILENT /SUPPRESSMSGBOXES /NOCANCEL /NORESTART /CLOSEAPPLICATIONS /LOG=<download folder>\setup.log
; (crates\update\src\install.rs) after the app has started to quit; the [Run] section below
; restarts the app after such a silent update.
;
; What people download is not this installer alone: build.ps1 appends it to fmb-setup.exe
; (crates\gui\src\setup), which shows a window in the look of the app and runs this one without
; a window. It passes the switches it gets, and these of its own:
;   /WINDOW=1         started from that window (which offers to start the app itself)
;   /PROGRESS=<file>  write the progress (0 to 100) to this file
; The uninstaller has switches too: /WINDOW=1 (asked already, by the app's own window) and
; /SETTINGS=1 (delete the settings).
;
; The Python app had no installer, so there is nothing to upgrade from: this AppId is new
; and must never change from 1.0.0 on.

#ifndef AppVersion
  #error AppVersion is not defined - build with packaging\build.ps1
#endif
#ifndef RootDir
  #error RootDir is not defined - build with packaging\build.ps1
#endif
#ifndef AppVersionNumeric
  #define AppVersionNumeric AppVersion
#endif
#ifndef OutDir
  #define OutDir RootDir + "\target\package\inner"
#endif
#ifndef StageDir
  #define StageDir RootDir + "\target\package\FRUC Motion Blur"
#endif

#define AppName "FRUC Motion Blur"
; Must stay "FRUC Motion Blur.exe": the Start menu and desktop shortcuts and the [Run] entries
; point at this name (build.ps1 renames cargo's fruc-motion-blur.exe to it).
#define AppExe "FRUC Motion Blur.exe"
; fmb_shell::APP_USER_MODEL_ID - the app sets the same id on its window at start-up, so a
; pinned shortcut and the running window share one taskbar button.
#define AppUserModelID "kanibal02.frucmotionblur"
#define ShortcutComment "Add motion blur to gameplay recordings"
; fmb_core::RUNNING_MUTEX_NAME - held by the app and by fmb.exe while they run. Checked by an
; interactive setup and by the uninstaller ([Code] below). It is deliberately not [Setup]
; AppMutex: with /SUPPRESSMSGBOXES that check would cancel a silent update whenever the app
; has not quite exited yet; setup closes the app through Restart Manager instead.
#define RunningMutex "FRUCMotionBlurRunning"
; fmb_core::SETUP_WINDOW_MUTEX_NAME - held by the window that asks whether to uninstall. It is the
; app's own exe, so the uninstaller waits until it is gone.
#define WindowMutex "FRUCMotionBlurSetupWindow"
; Must equal the AppId below plus "_is1" (Inno Setup's uninstall key convention).
#define UninstallKey "Software\Microsoft\Windows\CurrentVersion\Uninstall\{B4D7BA28-E7AA-4302-B6CF-F878404D74A2}_is1"

[Setup]
; Generated for FRUC Motion Blur 1.0.0 - never change it, or later versions install side by side
; instead of upgrading. (Not the video compressor's id.)
AppId={{B4D7BA28-E7AA-4302-B6CF-F878404D74A2}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=Kanibal02
AppPublisherURL=https://github.com/Kanibal02/fruc-motion-blur
AppSupportURL=https://github.com/Kanibal02/fruc-motion-blur/issues
AppUpdatesURL=https://github.com/Kanibal02/fruc-motion-blur/releases
DefaultDirName={autopf}\{#AppName}
DisableProgramGroupPage=yes
; Per-user install: no admin prompt, and {autopf} is %LOCALAPPDATA%\Programs. The updater
; starts setup without elevation, so this must stay "lowest".
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
; Rust's x86_64-pc-windows-msvc target needs Windows 10 or newer.
MinVersion=10.0
OutputDir={#OutDir}
; The update checker only recognises assets named FRUC-Motion-Blur-Setup-<version>.exe
; (crates\update\src\release.rs, SETUP_PREFIX).
OutputBaseFilename=FRUC-Motion-Blur-Setup-{#AppVersion}
SetupIconFile={#RootDir}\crates\gui\assets\icon.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
VersionInfoVersion={#AppVersionNumeric}
VersionInfoProductName={#AppName}
VersionInfoProductTextVersion={#AppVersion}
VersionInfoDescription={#AppName} Setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
; Restart Manager finds a running app through its files (the single-instance mutex is
; Local\kanibal02.frucmotionblur-<user SID>, a name setup cannot know). "force": during a silent
; update the app is already on its way out, and an exe that is still running when setup gets
; there must not make the update fail; an interactive install asks first ([Code]).
CloseApplications=force
; Relaunching is done by the [Run] section (the app does not register with Restart Manager);
; letting Restart Manager restart it as well could start it twice.
RestartApplications=no
; Two setups at once (a double-click while an update runs) would fight over the files.
SetupMutex=FRUCMotionBlurSetupMutex

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked
; Right-click on a video, Send to, FRUC Motion Blur: the app takes files from its command line.
Name: "sendto"; Description: "Add it to ""Send to"" in the right-click menu"

[Files]
; Settings and logs live in %LOCALAPPDATA%\FRUCMotionBlur (or settings.json next to the exe for
; portable use) and are never touched by setup or the uninstaller.
Source: "{#StageDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"; Comment: "{#ShortcutComment}"; AppUserModelID: "{#AppUserModelID}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"; Comment: "{#ShortcutComment}"; AppUserModelID: "{#AppUserModelID}"; Tasks: desktopicon
Name: "{usersendto}\{#AppName}"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"; Comment: "{#ShortcutComment}"; Tasks: sendto

[UninstallDelete]
; What the in-app updater left in the temp folder (crates\update\src\lib.rs,
; default_download_dir): a downloaded installer, a partial download, setup's log.
Type: filesandordirs; Name: "{%TEMP|{localappdata}\Temp}\FRUCMotionBlur-update"
; Small pictures of the clips for the list (crates\gui\src\thumbs.rs). The settings stay.
Type: filesandordirs; Name: "{localappdata}\FRUCMotionBlur\clip pictures"

[Run]
; Interactive install: the usual "Launch" checkbox on the last page.
Filename: "{app}\{#AppExe}"; Description: "Launch {#AppName}"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent
; Silent update (what the in-app updater runs): the app closed itself for the update and told
; the user it would restart, so start it again. A silent first install does not start it.
Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"; Flags: nowait; Check: IsSilentUpdate

[Code]
var
  WasInstalled: Boolean;
  HadDesktopIcon: Boolean;
  HadSendTo: Boolean;
  LastPercent: Integer;

// Started from the installer's own window (crates\gui\src\setup).
function FromWindow(): Boolean;
begin
  Result := ExpandConstant('{param:WINDOW|}') = '1';
end;

// Decided before anything is installed: afterwards the files and the uninstall entry exist
// either way. An interactive setup also asks to close a running app or fmb.exe first (what
// [Setup] AppMutex would do, without its effect on silent updates).
function InitializeSetup(): Boolean;
var
  Tasks: String;
begin
  WasInstalled := RegKeyExists(HKCU, '{#UninstallKey}') or RegKeyExists(HKLM, '{#UninstallKey}');
  // Tasks ticked by the previous install (comma-separated), to tell our shortcuts from ones
  // the user made by hand.
  Tasks := '';
  if not RegQueryStringValue(HKCU, '{#UninstallKey}', 'Inno Setup: Selected Tasks', Tasks) then
    RegQueryStringValue(HKLM, '{#UninstallKey}', 'Inno Setup: Selected Tasks', Tasks);
  HadDesktopIcon := Pos(',desktopicon,', ',' + Lowercase(Tasks) + ',') > 0;
  HadSendTo := Pos(',sendto,', ',' + Lowercase(Tasks) + ',') > 0;
  Result := True;
  if WizardSilent then
    Exit;
  while CheckForMutexes('{#RunningMutex}') do
  begin
    if MsgBox('{#AppName} is running.' + #13#10 + #13#10 +
      'Close it (and let any running fmb command finish), then click OK to go on.',
      mbError, MB_OKCANCEL) <> IDOK then
    begin
      Result := False;
      Exit;
    end;
  end;
end;

function IsSilentUpdate(): Boolean;
begin
  Result := WizardSilent and WasInstalled and not FromWindow;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  // Setup itself never removes the icon of a task that was ticked in an earlier install and
  // is unticked now. Only that case: a shortcut the user made by hand is kept.
  if (CurStep = ssPostInstall) and (FromWindow or not WizardSilent) and HadDesktopIcon and
     not WizardIsTaskSelected('desktopicon') then
    DeleteFile(ExpandConstant('{autodesktop}\{#AppName}.lnk'));
  if (CurStep = ssPostInstall) and (FromWindow or not WizardSilent) and HadSendTo and
     not WizardIsTaskSelected('sendto') then
    DeleteFile(ExpandConstant('{usersendto}\{#AppName}.lnk'));
  // Windows' list of apps opens the app's own question, which starts unins000.exe.
  // (QuietUninstallString stays Inno Setup's.)
  if CurStep = ssPostInstall then
    RegWriteStringValue(HKCU, '{#UninstallKey}', 'UninstallString',
      ExpandConstant('"{app}\{#AppExe}" --uninstall'));
end;

// The window that started this setup draws the progress.
procedure CurInstallProgressChanged(CurProgress, MaxProgress: Integer);
var
  Percent: Integer;
  Note: String;
begin
  Note := ExpandConstant('{param:PROGRESS|}');
  if (Note = '') or (MaxProgress <= 0) then
    Exit;
  Percent := Round(100.0 * CurProgress / MaxProgress);
  if Percent <> LastPercent then
  begin
    LastPercent := Percent;
    SaveStringToFile(Note, IntToStr(Percent), False);
  end;
end;

// A switch of the uninstaller, like /SETTINGS=1.
function HasSwitch(Name: String): Boolean;
var
  I: Integer;
begin
  Result := False;
  for I := 1 to ParamCount do
    if CompareText(ParamStr(I), Name) = 0 then
      Result := True;
end;

// Files of a running program cannot be deleted: uninstalling with the app open (or while
// fmb.exe renders) would leave the exe and the folder behind with no uninstall entry left to
// remove them. Ask to close it first. A silent uninstall cannot ask and goes on.
function InitializeUninstall(): Boolean;
var
  I: Integer;
begin
  Result := True;
  if HasSwitch('/WINDOW=1') then
  begin
    // the window that asked is the app's exe: it must have ended before the files go
    for I := 1 to 100 do
      if CheckForMutexes('{#WindowMutex}') then
        Sleep(100);
    Sleep(400);
  end;
  if UninstallSilent then
    Exit;
  while CheckForMutexes('{#RunningMutex}') do
  begin
    if MsgBox('{#AppName} is still running.' + #13#10 + #13#10 +
      'Close it (and let any running fmb command finish), then click OK to go on.',
      mbError, MB_OKCANCEL) <> IDOK then
    begin
      Result := False;
      Exit;
    end;
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Dir: String;
begin
  if (CurUninstallStep = usPostUninstall) and HasSwitch('/SETTINGS=1') then
  begin
    // Only what this app writes. settings.json and other logs there are the Python app's.
    // (RemoveDir removes empty folders only.)
    Dir := ExpandConstant('{localappdata}\FRUCMotionBlur');
    DeleteFile(Dir + '\settings-v2.json');
    DeleteFile(Dir + '\fruc-motion-blur.log');
    DeleteFile(Dir + '\fruc-motion-blur.old.log');
    DeleteFile(Dir + '\logs\render.log');
    DeleteFile(Dir + '\logs\render.old.log');
    RemoveDir(Dir + '\logs');
    RemoveDir(Dir);
  end;
  if (CurUninstallStep = usDone) and HasSwitch('/WINDOW=1') then
    SuppressibleMsgBox('{#AppName} was removed.', mbInformation, MB_OK, IDOK);
end;
