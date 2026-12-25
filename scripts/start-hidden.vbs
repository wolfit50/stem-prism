Option Explicit
Dim fso, shell, scriptDir, daemonScript, cmd, exitCode
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)
daemonScript = scriptDir & "\run-daemon.mjs"
cmd = "node.exe """ & daemonScript & """"
exitCode = shell.Run(cmd, 0, True)
WScript.Quit exitCode
