"""
我的第一个期货数据分析
分析沪金（AU）期货的技术指标
"""
from datetime import datetime
import matplotlib.pyplot as plt
from data.loaders.csv_loader import CSVDataLoader
from indicators import SimpleMovingAverage, RSI, ATR
from utils import setup_logging, get_logger

# 设置日志
setup_logging()
logger = get_logger(__name__)

def main():
    logger.info("开始分析沪金期货数据...")

    # 1. 加载数据
    loader = CSVDataLoader(data_directory='data/csv')

    # 如果你下载了沪金数据，使用真实数据
    # 如果没有，先运行: python scripts/download_china_futures.py
    try:
        data = loader.load_data(
            symbol='AU',  # 沪金
            start_date=datetime(2023, 1, 1),
            end_date=datetime(2023, 12, 31),
        )
        logger.info(f"成功加载 {len(data)} 行数据")
    except FileNotFoundError:
        logger.error("找不到AU数据文件，请先运行: python scripts/download_china_futures.py")
        return

    # 2. 计算技术指标
    logger.info("计算技术指标...")

    # 移动平均线
    sma_20 = SimpleMovingAverage(period=20)
    sma_60 = SimpleMovingAverage(period=60)

    data['SMA_20'] = sma_20.calculate(data)
    data['SMA_60'] = sma_60.calculate(data)

    # RSI
    rsi = RSI(period=14)
    data['RSI'] = rsi.calculate(data)

    # ATR (平均真实波幅)
    atr = ATR(period=14)
    data['ATR'] = atr.calculate(data)

    # 3. 打印统计信息
    logger.info("\n数据统计:")
    logger.info(f"日期范围: {data.index[0]} 到 {data.index[-1]}")
    logger.info(f"收盘价范围: {data['close'].min():.2f} - {data['close'].max():.2f}")
    logger.info(f"平均RSI: {data['RSI'].mean():.2f}")
    logger.info(f"平均ATR: {data['ATR'].mean():.2f}")

    # 4. 简单的交易信号
    # 金叉：短期均线上穿长期均线 -> 买入信号
    # 死叉：短期均线下穿长期均线 -> 卖出信号
    data['Signal'] = 0
    data.loc[data['SMA_20'] > data['SMA_60'], 'Signal'] = 1  # 金叉
    data.loc[data['SMA_20'] < data['SMA_60'], 'Signal'] = -1  # 死叉

    # 统计信号
    buy_signals = (data['Signal'] == 1).sum()
    sell_signals = (data['Signal'] == -1).sum()

    logger.info(f"\n交易信号统计:")
    logger.info(f"买入信号天数: {buy_signals}")
    logger.info(f"卖出信号天数: {sell_signals}")

    # 5. 可视化（可选）
    logger.info("\n数据前5行:")
    print(data[['close', 'SMA_20', 'SMA_60', 'RSI', 'ATR', 'Signal']].head())

    logger.info("\n分析完成！")
    logger.info("下一步可以尝试:")
    logger.info("  1. 修改参数（如改变SMA周期）")
    logger.info("  2. 添加更多指标")
    logger.info("  3. 运行: python examples/02_indicators_usage.py 学习更多")

if __name__ == "__main__":
    main()
