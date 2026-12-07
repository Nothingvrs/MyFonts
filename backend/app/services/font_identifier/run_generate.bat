@echo off
title Font Dataset Generator
echo ============================================
echo   Font Dataset Generator
echo   Families: 20
echo   Images per family: 10000
echo   Output: D:\MyFonts_dataset
echo ============================================
echo.
cd /d E:\MyFonts\MyFonts\backend
.venv\Scripts\python.exe -m app.services.font_identifier.generate_dataset --num-families 20 --samples-per-family 10000 --fresh
echo.
echo Generation complete!
pause
