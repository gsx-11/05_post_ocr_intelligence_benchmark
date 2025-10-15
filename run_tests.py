#!/usr/bin/env python
"""
Run all tests for the Post-OCR Intelligence Benchmark.
"""

import subprocess
import sys
from pathlib import Path


def run_test_file(test_file):
    """Run a single test file."""
    print(f"\n{'='*70}")
    print(f"Running: {test_file}")
    print('='*70)
    
    result = subprocess.run(
        [sys.executable, test_file],
        cwd=Path(__file__).parent,
        capture_output=False
    )
    
    return result.returncode == 0


def main():
    """Run all tests."""
    print("\n" + "🧪 " * 25)
    print("POST-OCR INTELLIGENCE BENCHMARK - TEST SUITE")
    print("🧪 " * 25)
    
    test_files = [
        'tests/test_shared.py',
        'tests/test_modules.py',
        'tests/test_integration.py'
    ]
    
    results = {}
    
    for test_file in test_files:
        test_path = Path(__file__).parent / test_file
        if test_path.exists():
            results[test_file] = run_test_file(test_path)
        else:
            print(f"⚠️  Test file not found: {test_file}")
            results[test_file] = False
    
    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    
    for test_file, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{status:15} {test_file}")
    
    total_tests = len(results)
    passed_tests = sum(results.values())
    
    print("\n" + "="*70)
    print(f"OVERALL: {passed_tests}/{total_tests} test files passed")
    
    if passed_tests == total_tests:
        print("✅ ALL TESTS PASSED! 🎉")
        print("="*70 + "\n")
        return 0
    else:
        print(f"⚠️  {total_tests - passed_tests} test file(s) failed")
        print("="*70 + "\n")
        return 1


if __name__ == '__main__':
    sys.exit(main())

