; Inno Setup 6 script for the Windows installer of Mapire.
;
; Build from the "omni" folder after "cargo xtask dist":
;   iscc /DAppVersion=3.0.0-beta.1 /DSourceDir=..\..\target\dist\Mapire-3.0.0-beta.1-windows-x64 packaging\windows\mapire.iss

#ifndef AppVersion
  #error Pass the version with /DAppVersion=...
#endif
#ifndef SourceDir
  #error Pass the folder of "cargo xtask dist" with /DSourceDir=...
#endif
#ifndef OutputDir
  #define OutputDir "..\..\target\dist"
#endif

[Setup]
AppId={{5C0E4B1D-6A0B-4B7E-9C53-2E6D3E0F7A41}
AppName=Mapire
AppVersion={#AppVersion}
AppVerName=Mapire {#AppVersion}
AppPublisher=Mapire Contributors
AppPublisherURL=https://github.com/jtg007/mapire
AppSupportURL=https://github.com/jtg007/mapire/issues
; The old editor (Mapire 2) lives in "Mapire" and stays usable beside this one.
DefaultDirName={autopf}\Mapire 3
DisableProgramGroupPage=yes
LicenseFile={#SourceDir}\LICENSE.txt
OutputDir={#OutputDir}
OutputBaseFilename=Mapire-{#AppVersion}-windows-x64-setup
SetupIconFile=mapire.ico
UninstallDisplayIcon={app}\mapire.ico
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
; Installs for the current user without administrator rights unless the user chooses otherwise.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ChangesAssociations=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "german"; MessagesFile: "compiler:Languages\German.isl"

[CustomMessages]
english.OpenWith=Offer Mapire under "Open with" for Source maps (.vmf)
german.OpenWith=Mapire unter „Öffnen mit“ für Source-Karten (.vmf) anbieten

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "openwith"; Description: "{cm:OpenWith}"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "mapire.ico"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\{code:ShortcutName}"; Filename: "{app}\mapire.exe"; IconFilename: "{app}\mapire.ico"
Name: "{autodesktop}\{code:ShortcutName}"; Filename: "{app}\mapire.exe"; IconFilename: "{app}\mapire.ico"; Tasks: desktopicon

[Registry]
; Only adds Mapire to "Open with". The program that opens .vmf files so far (often Hammer) stays.
Root: HKA; Subkey: "Software\Classes\.vmf\OpenWithProgids"; ValueType: string; ValueName: "Mapire3.Map"; ValueData: ""; Flags: uninsdeletevalue; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\Mapire3.Map"; ValueType: string; ValueName: ""; ValueData: "Source map"; Flags: uninsdeletekey; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\Mapire3.Map\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\mapire.ico"; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\Mapire3.Map\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\mapire.exe"" ""%1"""; Tasks: openwith

[Run]
Filename: "{app}\mapire.exe"; Description: "{cm:LaunchProgram,Mapire}"; Flags: nowait postinstall skipifsilent

[Code]
const
  OldEditorKey = 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{9B7D6C4E-8F21-4E53-9C4A-6E1F82A14D90}_is1';

{ The shortcut of the old editor is called "Mapire" too and must not be replaced. }
function ShortcutName(Param: String): String;
begin
  if RegKeyExists(HKCU, OldEditorKey) or RegKeyExists(HKLM, OldEditorKey) then
    Result := 'Mapire 3'
  else
    Result := 'Mapire';
end;
