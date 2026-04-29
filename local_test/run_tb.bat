@echo off
cd /d "%~dp0.."
if not exist "tf_events" (
    echo [ERROR] tf_events folder not found. Run training first.
    pause
    exit /b 1
)
echo TensorBoard starting at http://localhost:6006
echo Press Ctrl+C to stop.
tensorboard --logdir tf_events --port 6006 --bind_all
pause
