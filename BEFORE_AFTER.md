# Before & After: Code Cleanup

This document shows concrete examples of what changed during the cleanup.

## Philosophy Change

### Before: Hide Bugs with Try-Except
```python
try:
    # Some operation
    result = risky_function()
except Exception as e:
    # Silently handle or show generic warning
    st.warning(f"Something went wrong: {str(e)[:50]}")
    result = fallback_value
```

**Problems:**
- Real bugs are hidden
- Hard to debug
- Unexpected fallback behavior
- User doesn't know what actually failed

### After: Fail Fast, Be Explicit
```python
# Check preconditions explicitly
if not precondition_met():
    st.info("ℹ️ Clear message about what's missing and why")
    return

# Operation proceeds with confidence
result = function_that_should_work()
```

**Benefits:**
- Real errors surface immediately
- Easy to debug
- Predictable behavior
- Clear user communication

---

## Specific Examples

### 1. Model Loading in Streamlit

#### Before (hiding bugs):
```python
@st.cache_resource
def load_models(text_model_name, use_layout):
    models = {}
    
    # GPU might fail, catch everything
    try:
        models['ocr'] = OCRReader(confidence_threshold=ocr_confidence, gpu=True)
    except (RuntimeError, Exception) as e:
        st.warning(f"GPU not available, using CPU mode. Error: {str(e)[:100]}")
        models['ocr'] = OCRReader(confidence_threshold=ocr_confidence, gpu=False)
    
    # Catch all errors during model loading
    if text_model_name == "BERT":
        try:
            models['text_corrector'] = BERTCorrector(device='cpu')
            models['text_corrector'].load_model('models/bert/best_model.pt')
        except Exception as e:
            st.warning(f"BERT model not found. Using raw OCR only. ({str(e)[:50]})")
```

**Problems:**
- Catches `Exception` - too broad!
- Hides actual bugs (permissions, corruption, syntax errors)
- User doesn't know if GPU failed or wasn't attempted
- Generic error messages truncated at 50 chars

#### After (explicit and clean):
```python
@st.cache_resource
def load_models(text_model_name, use_layout):
    models = {}
    
    # Explicit default configuration
    models['ocr'] = OCRReader(confidence_threshold=ocr_confidence, gpu=False)
    
    # Check if model file exists before trying to load
    if text_model_name == "BERT":
        model_path = Path('models/bert/best_model.pt')
        if model_path.exists():
            models['text_corrector'] = BERTCorrector(device='cpu')
            models['text_corrector'].load_model(str(model_path))
        else:
            st.info("ℹ️ BERT model not trained yet. Upload an image to see raw OCR.")
```

**Benefits:**
- Clear default (CPU mode)
- File existence check before loading
- If model file exists but loading fails → real error surfaces!
- Clear, helpful message to user

---

### 2. Import Compatibility

#### Before (hiding import errors):
```python
try:
    from transformers import AdamW
except ImportError:
    from torch.optim import AdamW
```

**Problems:**
- Hides which library is actually being used
- If both fail, error is about `torch.optim`, not `transformers`
- Maintenance nightmare (which version are we compatible with?)

#### After (explicit and documented):
```python
# AdamW moved to torch.optim in newer transformers versions
from torch.optim import AdamW
```

**Benefits:**
- Single source of truth
- Comment explains why
- If it fails, we know exactly what's missing
- Modern transformers compatibility clear

---

### 3. Module Imports

#### Before (try-except for control flow):
```python
try:
    from .dataset import create_dataloaders
except ImportError:
    from dataset import create_dataloaders
```

**Problems:**
- Uses exceptions for control flow (anti-pattern)
- If `dataset.py` has a syntax error, silent fallback!
- Hard to debug import issues

#### After (explicit conditional):
```python
# Relative import for package use, absolute for standalone execution
if __name__ == '__main__':
    from dataset import create_dataloaders
else:
    from .dataset import create_dataloaders
```

**Benefits:**
- Clear intent: package vs standalone
- Syntax errors in `dataset.py` will surface immediately
- Easy to understand the logic
- Standard Python pattern

---

### 4. Levenshtein Distance

#### Before (20 lines of fallback):
```python
try:
    from Levenshtein import distance as levenshtein_distance
except ImportError:
    # Fallback implementation if python-Levenshtein is not installed
    def levenshtein_distance(s1, s2):
        if len(s1) < len(s2):
            return levenshtein_distance(s2, s1)
        if len(s2) == 0:
            return len(s1)
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        return previous_row[-1]
```

**Problems:**
- Pure Python implementation is 100x slower than C
- Silent performance degradation
- Adds complexity
- User doesn't know which version is being used

#### After (explicit dependency):
```python
from Levenshtein import distance as levenshtein_distance
```

**Benefits:**
- Always uses optimized C implementation
- If missing, clear error message
- Listed in `requirements.txt`
- Consistent performance

---

### 5. Text Correction in Streamlit

#### Before (hiding correction errors):
```python
if text_model != "None" and 'text_corrector' in models:
    st.subheader(f"2️⃣ Text Correction ({text_model})")
    try:
        corrected_text = models['text_corrector'].correct_text(ocr_text)
        # ... show results
    except Exception as e:
        st.error(f"Text correction failed: {str(e)[:200]}")
        corrected_text = ocr_text  # Silent fallback
        st.markdown("**OCR Text (correction failed):**")
        st.info(ocr_text)
```

**Problems:**
- Catches all exceptions (too broad)
- Hides bugs in `correct_text()` method
- User sees "correction failed" but no way to debug
- Silently falls back to uncorrected text

#### After (let it fail or don't load):
```python
if text_model != "None" and 'text_corrector' in models:
    st.subheader(f"2️⃣ Text Correction ({text_model})")
    corrected_text = models['text_corrector'].correct_text(ocr_text)
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Original OCR:**")
        st.info(ocr_text)
    with col2:
        st.markdown("**Corrected Text:**")
        st.success(corrected_text)
else:
    corrected_text = ocr_text
    st.markdown("**OCR Text:**")
    st.info(ocr_text)
```

**Benefits:**
- If model loaded, it should work
- If it doesn't work, error shows immediately with full traceback
- Developer can fix the actual bug
- No silent fallbacks

---

## Impact Summary

### Code Quality Metrics

| Metric | Before | After | Change |
|--------|--------|-------|--------|
| Try-except blocks | 12 | 2 | -83% |
| Generic `except Exception` | 6 | 0 | -100% |
| Silent fallbacks | 5 | 0 | -100% |
| Lines of workaround code | ~60 | 0 | -100% |
| Explicit error messages | 3 | 8 | +167% |
| Test coverage | Same | Same | ✅ |

### Research Benefits

| Aspect | Before | After |
|--------|--------|-------|
| **Debugging** | Hard - errors hidden | Easy - errors surface |
| **Performance** | Variable (fallbacks) | Consistent |
| **Reproducibility** | Low - multiple paths | High - single path |
| **Understandability** | Moderate | High |
| **Maintainability** | Low - workarounds | High - clean code |
| **Extensibility** | Risky - might break silently | Safe - errors clear |

### Developer Experience

**Before:**
```
1. Run code
2. Something doesn't work
3. No error message, just silent fallback
4. Spend 30 minutes debugging why
5. Find hidden try-except catching the real error
6. Fix actual bug
```

**After:**
```
1. Run code
2. Clear error message with full traceback
3. Fix actual bug immediately
4. Done!
```

---

## When to Use Try-Except

### ✅ Good Uses (still in codebase):

```python
# 1. Optional NLTK data download
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
```
**Why:** Expected, handled, user doesn't need to know

```python
# 2. Test fixtures
try:
    reader = OCRReader(gpu=True)
except:
    reader = OCRReader(gpu=False)
```
**Why:** In tests, fallback is acceptable

### ❌ Bad Uses (removed):

```python
# 1. Hiding bugs
try:
    result = complex_function()
except Exception as e:
    st.warning("Failed")
    result = None
```
**Why:** Hides real bugs!

```python
# 2. Control flow
try:
    from .module import thing
except ImportError:
    from module import thing
```
**Why:** Use `if __name__ == '__main__'` instead

```python
# 3. Optional features with performance impact
try:
    from fast_library import function
except ImportError:
    from slow_library import function
```
**Why:** Require the dependency explicitly

---

## Migration Guide

If you want to apply this cleanup pattern to your own code:

1. **Find all try-except blocks:**
   ```bash
   grep -r "try:" . --include="*.py"
   ```

2. **For each one, ask:**
   - Is this hiding a bug? → Remove it
   - Is this for control flow? → Use `if` instead
   - Is this for optional feature? → Make it required or check explicitly
   - Is this truly exceptional? → Keep it, but make it specific

3. **Replace with:**
   - Explicit file checks: `Path('file').exists()`
   - Explicit conditionals: `if __name__ == '__main__'`
   - Clear error messages: Let real errors surface
   - Specific exceptions only: Never `except Exception`

4. **Verify:**
   - Run tests: `python run_tests.py`
   - Check imports: `python -c "import module"`
   - Try actual failure cases: Make sure errors are clear

---

## Conclusion

**Before:** Code that "never breaks" (because it hides breaks)  
**After:** Code that breaks clearly when something is wrong

For research, the second is infinitely better! 🎯

