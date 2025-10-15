#!/bin/bash

# Post-OCR Intelligence Benchmark - Quick Start Script
# This script helps you get started with the project

echo ""
echo "🎉 =================================================="
echo "   POST-OCR INTELLIGENCE BENCHMARK - QUICK START"
echo "   =================================================="
echo ""

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check if we're in the right directory
if [ ! -f "requirements.txt" ]; then
    echo "❌ Error: Please run this script from the project root directory"
    exit 1
fi

echo "Select an option to get started:"
echo ""
echo "  1️⃣  Run Tests (verify everything works)"
echo "  2️⃣  Run Demo Scripts (see examples)"
echo "  3️⃣  Launch Streamlit App (interactive demo)"
echo "  4️⃣  Open Jupyter Notebooks (tutorials)"
echo "  5️⃣  Check Project Status"
echo "  6️⃣  View Documentation"
echo "  7️⃣  Generate Sample Training Data"
echo "  0️⃣  Exit"
echo ""
read -p "Enter your choice [0-7]: " choice

case $choice in
    1)
        echo -e "${BLUE}Running test suite...${NC}"
        python run_tests.py
        ;;
    2)
        echo -e "${BLUE}Running demo scripts...${NC}"
        echo ""
        echo "Demo 1: Metrics"
        python examples/demo_metrics.py
        echo ""
        echo "Demo 2: Synthetic Noise"
        python examples/demo_synthetic_noise.py
        echo ""
        echo "Demo 3: Evaluation"
        python examples/demo_evaluation.py
        ;;
    3)
        echo -e "${BLUE}Launching Streamlit app...${NC}"
        echo "App will open at http://localhost:8501"
        streamlit run streamlit_app/app.py
        ;;
    4)
        echo -e "${BLUE}Starting Jupyter Lab...${NC}"
        jupyter lab
        ;;
    5)
        echo -e "${BLUE}Project Status:${NC}"
        echo ""
        echo "📁 Files:"
        find . -type f \( -name "*.py" -o -name "*.md" -o -name "*.yml" \) ! -path "./.git/*" ! -path "./venv/*" | wc -l | xargs echo "  Python/Config files:"
        echo ""
        echo "📊 Modules:"
        ls -1 modules/ | wc -l | xargs echo "  Total modules:"
        echo ""
        echo "✅ Tests:"
        if [ -d "tests" ]; then
            ls -1 tests/test_*.py 2>/dev/null | wc -l | xargs echo "  Test files:"
        fi
        echo ""
        echo "📓 Documentation:"
        ls -1 *.md 2>/dev/null | wc -l | xargs echo "  Markdown files:"
        ;;
    6)
        echo -e "${BLUE}Opening documentation...${NC}"
        echo ""
        echo "Available documentation:"
        echo "  • README.md - Main documentation"
        echo "  • SETUP.md - Installation guide"
        echo "  • NEXT_STEPS.md - What to do next"
        echo "  • PROJECT_SUMMARY.md - Project overview"
        echo "  • CONTRIBUTING.md - How to contribute"
        echo ""
        read -p "Enter filename to view (or press Enter to skip): " doc_file
        if [ -n "$doc_file" ] && [ -f "$doc_file" ]; then
            less "$doc_file"
        fi
        ;;
    7)
        echo -e "${BLUE}Generating sample training data...${NC}"
        python examples/demo_synthetic_noise.py
        echo ""
        echo -e "${GREEN}✅ Sample data generated in data/sample/${NC}"
        echo "You can now use this for training experiments"
        ;;
    0)
        echo "Goodbye! 👋"
        exit 0
        ;;
    *)
        echo -e "${YELLOW}Invalid choice. Please try again.${NC}"
        exit 1
        ;;
esac

echo ""
echo -e "${GREEN}=================================================="
echo "   Task completed! 🎉"
echo "   =================================================="
echo -e "${NC}"

