"""
中国期货数据下载脚本

使用 AkShare 下载中国期货市场数据
AkShare 是免费的中文金融数据接口，无需注册

支持的交易所：
- 上海期货交易所（SHFE）: 铜、铝、锌、黄金、白银、螺纹钢等
- 大连商品交易所（DCE）: 豆粕、玉米、铁矿石等
- 郑州商品交易所（CZCE）: 白糖、棉花、PTA等
- 中国金融期货交易所（CFFEX）: 股指期货、国债期货

使用方法:
    1. 安装依赖: pip install akshare
    2. 运行脚本: python scripts/download_china_futures.py

文档: https://akshare.akfamily.xyz/
"""
import akshare as ak
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
import time

# 配置数据保存路径
DATA_DIR = Path("data/csv")
DATA_DIR.mkdir(parents=True, exist_ok=True)

# 定义要下载的中国期货品种
# 格式: "本地代码": ("AkShare代码", "中文名称", "交易所")
CHINA_FUTURES = {
    # 上海期货交易所 (SHFE)
    "CU": ("cu", "沪铜", "SHFE"),
    "AL": ("al", "沪铝", "SHFE"),
    "ZN": ("zn", "沪锌", "SHFE"),
    "AU": ("au", "沪金", "SHFE"),
    "AG": ("ag", "沪银", "SHFE"),
    "RB": ("rb", "螺纹钢", "SHFE"),
    "HC": ("hc", "热轧卷板", "SHFE"),
    "NI": ("ni", "沪镍", "SHFE"),
    "SN": ("sn", "沪锡", "SHFE"),

    # 大连商品交易所 (DCE)
    "M": ("m", "豆粕", "DCE"),
    "Y": ("y", "豆油", "DCE"),
    "A": ("a", "黄大豆1号", "DCE"),
    "C": ("c", "玉米", "DCE"),
    "I": ("i", "铁矿石", "DCE"),
    "J": ("j", "焦炭", "DCE"),
    "JM": ("jm", "焦煤", "DCE"),
    "P": ("p", "棕榈油", "DCE"),
    "L": ("l", "塑料", "DCE"),
    "V": ("v", "PVC", "DCE"),
    "PP": ("pp", "聚丙烯", "DCE"),

    # 郑州商品交易所 (CZCE)
    "SR": ("SR", "白糖", "CZCE"),
    "CF": ("CF", "棉花", "CZCE"),
    "TA": ("TA", "PTA", "CZCE"),
    "MA": ("MA", "甲醇", "CZCE"),
    "RM": ("RM", "菜粕", "CZCE"),
    "OI": ("OI", "菜油", "CZCE"),
    "FG": ("FG", "玻璃", "CZCE"),

    # 中国金融期货交易所 (CFFEX)
    "IF": ("IF", "沪深300股指", "CFFEX"),
    "IC": ("IC", "中证500股指", "CFFEX"),
    "IH": ("IH", "上证50股指", "CFFEX"),
}


def download_futures_data_akshare(symbol: str, ak_symbol: str, name: str, exchange: str):
    """
    使用AkShare下载期货数据

    Args:
        symbol: 本地使用的符号名称 (例如 "CU")
        ak_symbol: AkShare的符号 (例如 "cu")
        name: 中文名称
        exchange: 交易所代码
    """
    print(f"正在下载 {symbol} ({name}) 的数据...")

    try:
        # 使用 AkShare 获取期货主力连续合约数据
        # get_futures_daily 函数获取日线数据
        df = ak.get_futures_daily(symbol=ak_symbol)

        if df is None or df.empty:
            print(f"  [WARNING]️  {symbol}: 没有数据可下载")
            return

        # 标准化列名（转换为英文小写）
        column_mapping = {
            '日期': 'date',
            '开盘价': 'open',
            '最高价': 'high',
            '最低价': 'low',
            '收盘价': 'close',
            '成交量': 'volume',
            '持仓量': 'open_interest',
        }

        # 重命名列
        df = df.rename(columns=column_mapping)

        # 选择需要的列
        columns_to_keep = ['date', 'open', 'high', 'low', 'close', 'volume']
        if 'open_interest' in df.columns:
            columns_to_keep.append('open_interest')

        df = df[columns_to_keep]

        # 转换日期格式
        df['date'] = pd.to_datetime(df['date'])

        # 设置日期为索引
        df = df.set_index('date')

        # 按日期排序
        df = df.sort_index()

        # 删除缺失值
        df = df.dropna()

        # 保存到CSV
        output_file = DATA_DIR / f"{symbol}_daily.csv"
        df.to_csv(output_file)

        print(f"  [OK] 成功: {len(df)} 行数据已保存到 {output_file}")
        if len(df) > 0:
            print(f"    日期范围: {df.index[0].date()} 到 {df.index[-1].date()}")

    except Exception as e:
        print(f"  [ERROR] 错误: {symbol} 下载失败 - {e}")
        print(f"    提示: 可能需要检查 AkShare 文档确认正确的函数和参数")


def download_using_alternative_method(symbol: str, ak_symbol: str, name: str, exchange: str):
    """
    备用方法：使用期货主力连续合约数据

    Args:
        symbol: 本地使用的符号名称
        ak_symbol: AkShare的符号
        name: 中文名称
        exchange: 交易所代码
    """
    print(f"正在使用备用方法下载 {symbol} ({name}) 的数据...")

    try:
        # 获取期货主力连续合约
        df = ak.futures_main_sina(symbol=ak_symbol)

        if df is None or df.empty:
            print(f"  [WARNING]️  {symbol}: 没有数据可下载")
            return

        # 重命名列
        df.columns = ['date', 'open', 'high', 'low', 'close', 'volume', 'open_interest']

        # 转换日期
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date')

        # 保留需要的列
        df = df[['open', 'high', 'low', 'close', 'volume']]

        # 排序并去除缺失值
        df = df.sort_index().dropna()

        # 保存
        output_file = DATA_DIR / f"{symbol}_daily.csv"
        df.to_csv(output_file)

        print(f"  [OK] 成功: {len(df)} 行数据已保存")
        if len(df) > 0:
            print(f"    日期范围: {df.index[0].date()} 到 {df.index[-1].date()}")

    except Exception as e:
        print(f"  [ERROR] 备用方法也失败: {e}")


def main():
    """主函数"""
    print("=" * 70)
    print("中国期货数据下载工具 (使用 AkShare)")
    print("=" * 70)

    print(f"\n保存路径: {DATA_DIR.absolute()}\n")
    print("提示: AkShare 获取的是主力连续合约数据\n")

    # 询问用户要下载哪些品种
    print("可用的期货品种:")
    print("-" * 70)
    for symbol, (ak_symbol, name, exchange) in CHINA_FUTURES.items():
        print(f"  {symbol:6s} - {name:12s} ({exchange})")
    print("-" * 70)

    print("\n选项:")
    print("  1. 下载全部品种")
    print("  2. 下载指定品种 (输入品种代码，如: CU AL RB)")
    print("  3. 下载常用品种 (沪金、螺纹钢、豆粕、白糖、股指)")

    choice = input("\n请选择 (1/2/3) [默认=3]: ").strip() or "3"

    symbols_to_download = []

    if choice == "1":
        symbols_to_download = list(CHINA_FUTURES.keys())
    elif choice == "2":
        user_input = input("请输入品种代码 (空格分隔): ").strip().upper()
        symbols_to_download = user_input.split()
    else:  # choice == "3"
        symbols_to_download = ["AU", "RB", "M", "SR", "IF"]

    print(f"\n准备下载 {len(symbols_to_download)} 个品种...\n")

    # 下载数据
    success_count = 0
    for symbol in symbols_to_download:
        if symbol not in CHINA_FUTURES:
            print(f"[WARNING]️  未知品种: {symbol}")
            continue

        ak_symbol, name, exchange = CHINA_FUTURES[symbol]

        # 尝试下载
        try:
            download_using_alternative_method(symbol, ak_symbol, name, exchange)
            success_count += 1
        except:
            # 如果失败，尝试第一个方法
            try:
                download_futures_data_akshare(symbol, ak_symbol, name, exchange)
                success_count += 1
            except Exception as e:
                print(f"  [ERROR] 所有方法都失败: {e}")

        # 避免请求过快
        time.sleep(0.5)

    print("\n" + "=" * 70)
    print(f"下载完成! 成功: {success_count}/{len(symbols_to_download)}")
    print("=" * 70)
    print(f"\n数据已保存到: {DATA_DIR.absolute()}")
    print("\n下一步:")
    print("  1. 查看下载的CSV文件")
    print("  2. 运行: python examples/01_data_loading.py")
    print("\n注意:")
    print("  - AkShare 获取的是主力连续合约数据")
    print("  - 数据可能不包含最新的当天数据")
    print("  - 如果下载失败，请检查网络连接或稍后重试")


if __name__ == "__main__":
    main()
