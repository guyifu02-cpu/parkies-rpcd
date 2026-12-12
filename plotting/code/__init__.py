# -*- coding: utf-8 -*-
"""第四章出图代码包。

pfig/ 是公共包（路径 / 版式 / 翻译 / 落盘），_impl/ 下是各系列的
出图实现模块，figures.py 是 21 张图的统一入口。

包内模块一律用绝对包路径互相引用（如 from plotting.code.pfig import paths），
不再靠运行时改属性互相覆盖。
"""