@echo off
setlocal

cd /d "%~dp0"

set "PAGES=1"
set /p "PAGES=HLTV results pages to scrape (press Enter for 1): "

call "%~dp0run_update.bat" --run-once --no-open --pages %PAGES% %*
set "EXIT_CODE=%ERRORLEVEL%"

echo.
if not "%EXIT_CODE%"=="0" (
    echo Run failed with exit code %EXIT_CODE%.
) else (
    echo Run finished successfully.
)
pause

exit /b %EXIT_CODE%
