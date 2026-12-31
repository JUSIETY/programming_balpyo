@echo off
rem Record the mission with the camera close to the robot. No training.
cd /d C:\IsaacLab
call isaaclab.bat -p "%~dp0run_dk2_plan.py" --map wooddoorsareeasy --record --close
echo.
echo Video folder: %~dp0videos
if exist "%~dp0videos" start "" "%~dp0videos"
pause
