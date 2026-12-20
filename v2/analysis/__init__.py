"""V2 分析层：实验指标、论文版式、成图与路径。

子模块刻意保持轻量：paths 只有路径，style 只有版式常量，metrics 只依赖 numpy/csv，
figures 才引入 matplotlib。导入本包不会触发任何绘图副作用。
"""
