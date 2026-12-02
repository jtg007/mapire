; Inno Setup 6 installer script for Mapire (Windows x64)
;
; Build from repository root after running `python build_exe.py`:
;   iscc /DMyAppVersion=2.0.0 packaging\windows\mapire.iss

#ifndef MyAppName
  #define MyAppName "Mapire"
#endif
#ifndef MyAppVersion
  #define MyAppVersion "2.0.0"
#endif
#ifndef MyAppPublisher
  #define MyAppPublisher "Mapire Contributors"
#endif
#ifndef MyAppURL
  #define MyAppURL "https://github.com/jtg007/mapire"
#endif
#ifndef MyAppExeName
  #define MyAppExeName "Mapire.exe"
#endif
#ifndef MySourceDir
  #define MySourceDir "..\..\dist\Mapire"
#endif
#ifndef MyOutputDir
  #define MyOutputDir "..\..\dist"
#endif

[Setup]
AppId={{9B7D6C4E-8F21-4E53-9C4A-6E1F82A14D90}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}/issues
AppUpdatesURL={#MyAppURL}/releases
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
LicenseFile=..\..\LICENSE
OutputDir={#MyOutputDir}
OutputBaseFilename={#MyAppName}-{#MyAppVersion}-Windows-x64-Setup
SetupIconFile=mapire.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
; Allow non-admin per-user install by default while still letting admins install for all users.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ChangesAssociations=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "german"; MessagesFile: "compiler:Languages\German.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "associateproject"; Description: "Register {#MyAppName} in 'Open with' for project (.json) and Source map (.vmf) files"; GroupDescription: "File associations:"

[Files]
Source: "{#MySourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Registry]
; Windows Shell resolves extensions from the final dot, so register OpenWithProgids on .json and .vmf
; (adds Mapire to Explorer's "Open with" menu without hijacking existing default .json / Hammer .vmf handlers).
Root: HKA; Subkey: "Software\Classes\.json\OpenWithProgids"; ValueType: string; ValueName: "Mapire.Project"; ValueData: ""; Flags: uninsdeletevalue; Tasks: associateproject
Root: HKA; Subkey: "Software\Classes\.vmf\OpenWithProgids"; ValueType: string; ValueName: "Mapire.VMFScene"; ValueData: ""; Flags: uninsdeletevalue; Tasks: associateproject
Root: HKA; Subkey: "Software\Classes\Mapire.Project"; ValueType: string; ValueName: ""; ValueData: "Mapire Project File"; Flags: uninsdeletekey; Tasks: associateproject
Root: HKA; Subkey: "Software\Classes\Mapire.Project\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\{#MyAppExeName},0"; Tasks: associateproject
Root: HKA; Subkey: "Software\Classes\Mapire.Project\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#MyAppExeName}"" ""%1"""; Tasks: associateproject
Root: HKA; Subkey: "Software\Classes\Mapire.VMFScene"; ValueType: string; ValueName: ""; ValueData: "Source VMF Map (Mapire Overlay)"; Flags: uninsdeletekey; Tasks: associateproject
Root: HKA; Subkey: "Software\Classes\Mapire.VMFScene\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\{#MyAppExeName},0"; Tasks: associateproject
Root: HKA; Subkey: "Software\Classes\Mapire.VMFScene\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#MyAppExeName}"" ""%1"""; Tasks: associateproject

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
