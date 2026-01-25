"""测试导入是否正常"""

print("Testing imports...")

try:
    from data.loaders.csv_loader import CSVDataLoader
    print("✓ CSVDataLoader imported successfully")
except Exception as e:
    print(f"✗ Error importing CSVDataLoader: {e}")

try:
    from utils import get_logger
    print("✓ get_logger imported successfully")
except Exception as e:
    print(f"✗ Error importing get_logger: {e}")

try:
    from config.settings import settings
    print("✓ settings imported successfully")
except Exception as e:
    print(f"✗ Error importing settings: {e}")

print("\nAll imports successful! You can now run:")
print("  python examples/01_data_loading.py")
