@echo off
cd /d C:\IsaacLab
call isaaclab.bat -p "%~dp0run_dk2_plan.py" --map wooddoorsareeasy --record
echo.
echo Video folder: %~dp0videos
if exist "%~dp0videos" start "" "%~dp0videos"
pause
