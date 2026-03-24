@echo off
echo =============================================
echo  RAG Chatbot - Dependency Installer
echo  Python 3.13 + Windows compatible
echo =============================================
echo.

echo [1/3] Installing core RAG dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Core install failed. Check the output above.
    pause
    exit /b 1
)

echo.
echo [2/3] Installing tornado (pre-built binary only)...
pip install --only-binary :all: tornado
if errorlevel 1 (
    echo.
    echo WARNING: tornado binary install failed.
    echo Trying alternative: pip install tornado --pre
    pip install tornado --pre --only-binary :all:
)

echo.
echo [3/3] Installing Streamlit...
pip install --only-binary :all: streamlit
if errorlevel 1 (
    echo ERROR: Streamlit install failed.
    echo Try manually: pip install streamlit --only-binary :all:
    pause
    exit /b 1
)

echo.
echo =============================================
echo  All dependencies installed successfully!
echo.
echo  Next steps:
echo    1. Add your OpenAI key to .env
echo       OR set USE_OLLAMA=True in rag_chain.py
echo    2. python ingest.py
echo    3. streamlit run app.py
echo =============================================
pause
