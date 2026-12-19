"""从 V3 存档导出五页中文报告。仅在报告阶段运行，实证数字针对本版冻结文件。"""
from io import BytesIO
from pathlib import Path
import argparse
import csv
import json
import re

from pypdf import PdfReader, PdfWriter
from pypdf.generic import ArrayObject, DictionaryObject, NameObject, NumberObject, TextStringObject
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
COURSE = ROOT / "outputs/locked_walk/course"
REVIEW = ROOT / "outputs/locked_review"
W, H = A4
L, R = 44, W-44
TW = R-L
INK, TEAL, DIM, GRAY = "#132E43", "#006D68", "#445E70", "#647A87"
LIGHT, PALE, TINT = "#CFDDE1", "#F2F6F7", "#E4F4F1"
RED, BLUE = "#AE4734", "#456595"
C = colors.HexColor


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_json(path):
    return json.loads(path.read_text("utf-8"))


def width(s, sz, face="Y"):
    return pdfmetrics.stringWidth(s, face, sz)


class Paper:
    def __init__(self, c):
        self.c = c
        self.info = load_json(COURSE/"summary.json")
        self.audit = load_json(REVIEW/"comparison/proof.json")
        self.rows = read(COURSE/"daily.csv")
        self.orders = read(COURSE/"orders.csv")
        self.months = read(COURSE/"months.csv")
        rule = (COURSE.parent/"selection/frozen.sha256").read_text("ascii").strip()
        if (self.info["frozen_sha256"] != rule or rule != self.audit["frozen"]
                or rule != "dc35ec68cfbe267abb0f4a9af2cc3f71dfece99d8fbb5a63c6e4c23804fde27a"
                or len(self.rows) != 252 or len(self.orders) != 134
                or abs(self.info["course"]["final_equity"]-193992.8779598157) > 1e-6):
            raise ValueError("本报告只适用于归档的 V3 方案")
        self.page = 0

    def rect(self, x, y, w, h, color):
        self.c.setFillColor(C(color))
        self.c.rect(x, H-y-h, w, h, fill=1, stroke=0)

    def line(self, x, y, x2, y2, color=LIGHT, weight=.6):
        self.c.setLineWidth(weight)
        self.c.setStrokeColor(C(color))
        self.c.line(x, H-y, x2, H-y2)

    def t(self, x, y, value, size=10, face="Y", color=INK, align="left"):
        value = str(value)
        w = width(value, size, face)
        x -= {"left": 0, "right": w, "center": w/2}[align]
        if x < 12 or x+w > W-12 or y > H-12:
            raise ValueError(f"页面越界 {self.page} {x:.2f} {y:.2f} {value}")
        self.c.setFont(face, size)
        self.c.setFillColor(C(color))
        self.c.drawString(x, H-y, value)

    def para(self, y, s, x=L, w=TW, size=10.6, leading=18.2, color=INK, maxlines=None):
        lines, line = [], ""
        tokens = re.findall(r"[A-Za-z0-9+.,/%_:-]+|.", s)
        for token in tokens:
            if width(line+token, size) > w and line:
                if token in "，。！？、）》】）]”%":
                    tail = line[-1]
                    line = line[:-1]
                else:
                    tail = ""
                lines.append(line.rstrip())
                line = tail
            line = (line+token).lstrip()
        if line:
            lines.append(line.rstrip())
        if maxlines and len(lines) > maxlines:
            raise ValueError((self.page, y, maxlines, lines))
        for i, ln in enumerate(lines):
            self.t(x, y+i*leading, ln, size, color=color)
        return y+(len(lines)-1)*leading

    def header(self, n, label, title, subtitle):
        self.page = n
        self.c.bookmarkPage("p"+str(n))
        self.c.addOutlineEntry(title, "p"+str(n))
        self.rect(L, 28, 4.2, 10, TEAL)
        self.t(L+12, 37, "机器学习投资课程作业    /    题目一", 9.1, "B", TEAL)
        self.t(R, 37, label, 9.1, "B", DIM, "right")
        self.line(L, 48, R, 48)
        self.t(L, 82, title, 21.6, "B")
        if subtitle:
            self.t(L, 105, subtitle, 10, "Y", DIM)
        self.line(L, 798, R, 798)
        self.t(L, 815, "创业板指  399006    /    2025.10.10 - 2026.10.23", 8.25, "Y", GRAY)
        self.t(R, 815, f"V3     /     {n}  of  5", 9, "N", DIM, "right")

    def sec(self, y, text):
        self.t(L, y, text, 13.6, "B", TEAL)

    def table(self, top, widths, data, step=24, size=9.8, left=(0,), accent=()):
        x0 = L
        for i, row in enumerate(data):
            y = top + i*step
            x = x0
            if i == 0 or i in accent or i % 2 == 0:
                self.rect(x, y, sum(widths), step, INK if i == 0 else TINT if i in accent else PALE)
            face = "B" if i == 0 or i in accent else "Y"
            for j, (w, v) in enumerate(zip(widths, row, strict=True)):
                if width(v, size, face) > w-13:
                    raise ValueError((self.page, y, w, v, width(v, size, face)))
                self.t(x+8 if j in left else x+w-8, y+.5*step+.36*size, v, size, face,
                       "#FFFFFF" if i == 0 else TEAL if i in accent else INK,
                       "left" if j in left else "right")
                x += w
        self.line(x0, top+len(data)*step, x0+sum(widths), top+len(data)*step)
        return top+len(data)*step

    def note(self, top, h, text, style=TEAL):
        self.rect(L, top, TW, h, TINT if style == TEAL else PALE)
        self.rect(L, top, 2.7, h, style)
        bottom = self.para(top+18, text, L+12, TW-24, 10.1, 16.5, style)
        if bottom > top+h-6:
            raise ValueError((top, h, text))

    def field(self, key, value, x, y, w):
        self.line(x, y+4, x+w, y+4, GRAY)
        if value:
            if width(value, 10.3) > w-4:
                raise ValueError("署名太长，请缩短分隔符")
            self.t(x+2, y, value, 10.3)
        else:
            self.c.acroForm.textfield(name=key, x=x+1, y=H-y-3, width=w-2, height=15,
                                     fontName="Helvetica", fontSize=10, borderWidth=0,
                                     textColor=C(INK), fillColor=colors.white, borderColor=None,
                                     forceBorder=False, maxlen=12 if key == "sender" else 32)

    def overview(self, sender, members):
        self.header(1, "研究问题与数据", "创业板指数增强的滚动预测与回测", "")
        self.t(L, 112, "提交人", 10.3, "B")
        self.field("sender", sender, L+40, 112, 103)
        self.t(L+166, 112, "其他组员", 10.3, "B")
        self.field("members", members, L+216, 112, TW-216)
        self.sec(150, "摘要")
        self.para(174, "本文研究在每天开盘前，能否用已经公布的行情决定持有创业板指或保留现金。"
                  "我们用岭回归预测当日收盘点位，同时估计从本次开盘持有到下次开盘的风险。"
                  "模型按过去的交易日顺序验证，考核期内每天预测一次，每过 20 个交易日更新参数。"
                  "同样投入 10 万元并扣除双边费用，策略期末为 193,992.88 元，持续持有为 83,004.19 元。", maxlines=5)
        self.rect(L, 255, TW, 65, PALE)
        for j, (label, val) in enumerate([("区间净收益", "+93.99%"), ("相对持有的超额收益", "+110.99 个百分点"),
                                          ("最大收盘回撤", "8.93%")]):
            x = L + (0, 153, 357)[j]
            if j:
                self.line(x, 266, x, 309)
            self.t(x+13, 276, label, 9.2, "Y", DIM)
            self.t(x+13, 303, val, 16.6 if j == 1 else 18.1, "B", TEAL)
        self.para(342, "收盘点位的平均绝对误差只比沿用昨收少 0.27 点。交易表现还受盘前辅助信号、空仓时机及成交成本影响。"
                  "本次属于历史回测，早期研究已接触过考核期行情。", color=DIM, maxlines=2)
        self.sec(396, "1    数据范围与预处理")
        self.table(411, [161, 122, 117, TW-400], [
            ["来源和内容", "历史起始日", "历史截止日", "历史 / 考核行数"],
            ["课程创业板指日线", "2010-06-01", "2025-10-09", "3,728 / 252"],
            ["新浪境内指数与 ETF", "2018-01-02", "2025-10-09", "1,883 / 252"],
            ["Yahoo Finance 美股行情", "2014-07-24", "2025-10-08", "2,820 / 261"],
            ["Yahoo Finance 风险候选", "2017-12-20", "2025-10-08", "1,960 / 261"]], step=23.5)
        self.para(551, "按交易所当地日期排序，检查重复、开高低收关系和成交量额，剔除考核结束后的记录。"
                  "境内特征至少滞后一个交易日。ETF 是能像股票一样在交易所买卖的基金。这里用它和所跟踪指数的相对价格变化衡量市场分歧。"
                  "创业板 ETF 在 2021 年 2 月 8 日缺一条行情，受影响的标准化价差项记为中性值 0。", maxlines=4)
        self.sec(645, "2    每个交易日的先后顺序")
        for i, (clock, head, detail) in enumerate([
            ("09:00", "生成信号", "使用境内昨收及已结束的美股交易，先写下预测和目标仓位。"),
            ("09:30", "模拟成交", "按指数开盘点位执行已写下的指令。新仓不赚买入前的跳空。"),
            ("收盘后", "更新历史", "按收盘点位记账，加入当天行情。到下一次重训时才更新系数。")]):
            y = 674+i*26
            self.t(L, y, clock, 10.5, "B", TEAL)
            self.t(L+60, y, head, 10.5, "B")
            self.t(L+126, y, detail, 10.45)
        self.line(L, 741, R, 741)
        self.para(760, "注  美股按当地交易日期严格早于中国预测日对齐。美国 10 月 9 日行情归入北京时间 10 月 10 日盘前，"
                  "不进入历史选模。其余时间均用北京时间。截断行数见 outputs/locked_review/checks/sources.json。", size=9.15, leading=14, color=DIM,
                  maxlines=2)
        self.c.showPage()

    def models(self):
        self.header(2, "模型与交易规则", "从收盘点位预测到盘前持仓决定",
                    "价格模型回答今天可能收在哪里。持仓模型另算从开盘买入后可能得到的收益。")
        self.sec(143, "3    用 25 项指标预测收盘点位")
        self.para(166, "以课程日线为主，借鉴技术交易规则的研究 [1]，构建 1 至 20 日涨跌、历史单日收益、"
                  "5 至 60 日均线偏离、波动率、日内振幅、上下影线、成交量额变化和 20 日价格位置。"
                  "这些指标常会一起变化，岭回归 [2] 通过限制系数的平方和，减轻相似指标重复放大预测的影响。", maxlines=4)
        self.note(228, 47, "预测收盘点位 = 昨日收盘点位 ×（1 + 预测收益率）。训练目标是当日收盘相对昨收的简单收益，"
                  "仅在训练中将其限制在正负 5% 内。评价预测误差和账户盈亏均使用实际行情。")
        self.para(299, "每次取最近 1,260 条已有答案的样本，在窗内计算均值和标准差。将标准化后的价格特征限制在正负 4 以内，"
                  "岭回归惩罚系数取样本数 1,260。每轮的模型参数固定 20 个交易日，盘前输入每天更新。", maxlines=3)
        self.sec(363, "4    持仓、风险与价差模型")
        self.para(386, "实际买入时，昨收到今开的涨跌已经发生。因此另建三类模型，训练答案均覆盖本次开盘到下次开盘，"
                  "只有第二个开盘价已经揭晓才可使用。", maxlines=2)
        blocks = [
            ("持仓意愿", "取 8 项量价指标，用逻辑函数输出 0 到 1 的评分。借鉴直接优化交易表现的思路 [3]，"
             "优化对数收益，同时扣除换仓成本并限制参数大小。这个评分不代表上涨概率。"),
            ("开盘风险", "将 29 项境内外特征输入岭回归，同时估计开盘到开盘的对数收益和方向。"
             "对数收益标签限于正负 5%，方向标签取符号乘 0.016，两个预测的均值用于控制风险。"),
            ("ETF 价差", "以创业板、沪深 300、中证 500、上证 50 四组基金与指数的比值生成 16 项指标。"
             "用岭回归预测波动调整后的收益和方向，再用之前 126 次输出衡量今天的信号强度。")]
        for j, (key, val) in enumerate(blocks):
            y = 433 + j*49
            self.line(L, y-15, R, y-15)
            self.t(L, y, key, 10.2, "B", TEAL)
            self.para(y, val, L+69, TW-69, 9.95, 16.1, maxlines=2)
        self.sec(580, "5    什么时候买入，什么时候留现金")
        self.para(603, "满足任一条件即可考虑持有。① 预测涨幅超过 0.15% 且持仓意愿超过 0.5。② 美国三大股指平均对数收益低于 "
                  "-1%。③ 美国三个周期板块的平均日内表现低于负一个历史标准差。④ 大盘相对创业板的日内优势超过历史 75% 分位。"
                  "⑤ ETF 价差信号比历史均值高出 1.5 个标准差。后三项均参考之前 126 个交易日。", maxlines=4)
        self.para(690, "任一风险条件成立则空仓。开盘风险评分不高于 -0.003，或成交量相对三日均量的对数比低于此前 63 日均值 "
                  "1.5 个标准差，或境外风险指标超过此前 126 日均值 1.5 个标准差。无入场理由时同样空仓。", maxlines=3)
        self.note(741, 46, "首日开盘前，已知昨收 3,261.82 点，预测收盘 3,267.96 点，持仓评分 0.873。"
                  "价格条件成立且风控放行，按开盘 3,230.46 点买入。当天实际收盘 3,113.26 点，账户亏损 3.68%。", DIM)
        self.c.showPage()

    def validation(self):
        self.header(3, "历史选模与预测评价", "用考核前的 668 个交易日比较方案",
                    "保持时间顺序。历史数据决定模型和阈值，考核数据只按日期进入已固定的更新流程。")
        self.sec(142, "6    如何从 375 套方案中选出一套")
        self.para(166, "从 2018 年开始生成逐日历史预测，2023 年开始评分。价格预测部分比较岭回归、极端随机树和三种时序卷积网络组合。"
                  "网络组合分别使用 10 个模型的平均预测，或要求其中至少 5 个、6 个看涨。每种预测搭配 0.05%、0.10%、0.15% 三档门槛"
                  "及 25 种信号与风控配置。", maxlines=4)
        self.para(249, "每段从现金开始，买卖每边额外计入 0.05% 滑点。按各段年化对数收益均值的 75% 加最差段的 25%，"
                  "减去最大回撤的 50% 评分。自身得分与同组门槛平均得分各占一半，以减少恰好挑中某个门槛的影响。", maxlines=3)
        self.table(304, [167, 108, 108, TW-383], [
            ["历史验证段", "加滑点净收益", "最大收盘回撤", "去掉该段后排名"],
            ["2023 年", "+0.83%", "12.45%", "第 6 名"],
            ["2024 年", "+46.67%", "10.11%", "第 118 名"],
            ["2025 年至 10 月 9 日", "+26.18%", "12.46%", "第 3 名"]], step=23.5)
        self.para(419, "入选方案为岭回归、0.15% 门槛、ETF 价差与量能和海外风险过滤。去掉 2024 年的评分后，"
                  "原方案降至第 118 名，可见 2024 年对排名影响很大。此处仅重算排名，未更换策略。", maxlines=3)
        self.sec(490, "7    历史对照与是否替换模型")
        self.para(513, "在原版之外增加 35 种历史对照，测试第二个回归模型、预测平均及开盘风控。用 2023 和 2024 年筛选后，"
                  "仅一项进入 2025 年考核前的 184 日复核。该方案在两项新预测均低于 -0.25% 时空仓。", maxlines=3)
        self.para(576, "同样扣费，新增规则收益 23.90%，原版 32.65%。额外加滑点后，最大回撤分别为 12.73% 和 12.46%。"
                  "未达到预定条件，保留原版。该段已参与原版排名，这次比较只作历史诊断。", maxlines=3)
        self.sec(646, "8    考核期价格预测表现")
        self.table(661, [173, 107, 113, TW-393], [
            ["252 次收盘预测", "平均绝对误差", "均方根误差", "平均绝对百分误差"],
            ["沿用前一日收盘", "58.60 点", "77.29 点", "1.695%"],
            ["岭回归", "58.33 点", "77.16 点", "1.688%"]], step=22, size=9.3, accent=(2,))
        self.para(747, "涨跌方向命中 134 次（53.17%）。将连续 20 日作为一组，有放回抽样 10,000 次，"
                  "平均绝对误差之差的 95% 区间为 -0.92 至 +0.44 点，含 0。单年证据不足以断言价格模型稳定优于昨收。", size=9.8,
                  leading=15.2, color=DIM, maxlines=3)
        self.c.showPage()

    def chart(self):
        x0, x1 = L+36, R-5
        dx = (x1-x0)/len(self.rows)
        dates = {q["date"]: i for i, q in enumerate(self.rows, 1)}
        for off, tag, color in [(0, "策略账户", TEAL), (97, "指数买入持有", BLUE)]:
            self.line(L+off, 139, L+off+16, 139, color, 2.0)
            self.t(L+off+21, 142, tag, 9.6, "Y", DIM)
        self.t(R, 142, "每日收盘资产（万元）", 9.5, "Y", DIM, "right")
        for val in [8, 10, 12, 14, 16, 18, 20]:
            y = 159+(20-val)*11.2
            self.line(x0, y, x1, y, LIGHT, 1.1 if val == 10 else .45)
            self.t(x0-8, y+3, str(val), 8.8, "N", DIM, "right")
        for column, color in [("hold_equity", BLUE), ("equity", TEAL)]:
            prices = [10]+[float(row[column])/10000 for row in self.rows]
            graph = self.c.beginPath()
            graph.moveTo(x0, H-271)
            for j, value in enumerate(prices[1:], 1):
                graph.lineTo(x0+j*dx, H-159-(20-value)*11.2)
            self.c.setStrokeColor(C(color))
            self.c.setLineJoin(1)
            self.c.setLineWidth(1.6 if column == "equity" else 1.05)
            self.c.drawPath(graph, stroke=1, fill=0)
            self.c.setFillColor(C(color))
            self.c.circle(x1, H-159-(20-prices[-1])*11.2, 2.3, fill=1, stroke=0)
        for j, (name, code, color) in enumerate([("买入", "BUY", TEAL), ("卖出", "SELL", RED)]):
            y = 313 + j*13
            self.t(x0-8, y+3, name, 8.5, "B", color, "right")
            self.line(x0, y, x1, y, LIGHT, .4)
            for order in self.orders:
                if order["side"] == code:
                    x = x0+dates[order["date"]]*dx
                    self.line(x, y-3.8, x, y+3.8, color, 1.15)
        self.t(L, 355, "收盘回撤", 9.7, "B", RED)
        self.t(R, 355, "从此前收盘最高资产下跌的比例", 9.3, "Y", DIM, "right")
        for value in [0, 5, 10]:
            y = 368+value*6.7
            self.t(x0-8, y+3, str(value)+"%", 8.8, "N", DIM, "right")
            self.line(x0, y, x1, y, LIGHT, .6)
        poly = self.c.beginPath()
        poly.moveTo(x0, H-368)
        for j, row in enumerate(self.rows, 1):
            poly.lineTo(x0+j*dx, H-368-float(row["drawdown"])*670)
        poly.lineTo(x1, H-368)
        poly.close()
        self.c.setFillColor(C("#F5DBD2"))
        self.c.setStrokeColor(C(RED))
        self.c.setLineWidth(.85)
        self.c.drawPath(poly, fill=1, stroke=1)
        for j in [0, 3, 6, 9, 12]:
            month = self.months[j]["month"]
            x = x0+dx*next(i for i, row in enumerate(self.rows, 1) if row["date"].startswith(month))
            self.t(min(R-19, x), 452, month.replace("-", "."), 8.65, "N", DIM, "center")
        self.t(L, 473, "图 1    策略与基准均以 10 万元起步。横轴按交易日排列，短竖线各代表一笔实际模拟成交。", 9.15, "Y", DIM)

    def performance(self):
        self.header(4, "账户表现与风险", "同一笔 10 万元，两种持仓结果",
                    "模拟按创业板指开盘点位成交。单边费用为成交金额的 0.05%，无杠杆，只做多，买入当天不能卖出。")
        self.chart()
        s, b = self.info["course"], self.info["buy_hold"]
        self.table(490, [126, 105, 90, 103, TW-424], [
            ["考核期账户", "期末资产（元）", "净收益率", "最大收盘回撤", "完整交易"],
            *[[name, f"{v['final_equity']:,.2f}", f"{v['net_return']:+.2%}",
               f"{v['max_drawdown']:.2%}", f"{v['roundtrips']} 次"]
              for name, v in [("滚动择时", s), ("首日买入持有", b)]]], step=23, size=9.5, accent=(1,))
        self.para(581, "两组都从首日开盘开始，按相同费率计费，末日按收盘价清算已有持仓。策略末日虽有买入信号，"
                  "因无法在考核期内满足次日卖出限制，空仓时不再开新仓。超额收益以两组扣费后收益率之差计算。", maxlines=3)
        self.sec(648, "9    交易成本与亏损阶段")
        self.para(671, "67 次完整交易中 49 次盈利，累计双向成交额 1,848.48 万元，手续费 9,242.39 元。"
                  "原持仓隔夜盈亏合计 +44,459.89 元，开盘调仓后日内盈亏合计 +58,775.38 元，减去费用后净赚 93,992.88 元。", maxlines=3)
        self.para(734, "2026 年 6 月收益 +21.59%，7 月为 -4.09%。账户从 6 月 30 日的 177,666.15 元降到 7 月 13 日的 "
                  "161,809.35 元，8 月 31 日重回前高。日线估算的盘中最大回撤约 11.56%，盘中路径未知。", maxlines=3)
        self.c.showPage()

    def limits(self):
        self.header(5, "稳健性与结论", "成交条件会改变结果，历史选择也有局限",
                    "固定同一组盘前目标，只改变成交价格和成本。表内结果均未用于事后调整规则。")
        self.sec(141, "10    换一种成交条件，收益还剩多少")
        slips = read(COURSE/"slippage.csv")
        execution = read(COURSE/"execution.csv")
        cases = [("指数开盘，单边手续费 0.05%", execution[0]),
                 ("另加单边滑点 0.05%", next(s for s in slips if float(s["extra_slip_bp"]) == 5)),
                 ("另加单边滑点 0.10%", execution[1]),
                 ("指数推迟到当天 10:00 成交", execution[2]),
                 ("创业板 ETF 159915 开盘，整百份", execution[5])]
        self.table(157, [259, 121, TW-380], [
            ["成交模拟", "净收益率", "最大收盘回撤"],
            *[[k, f"{float(r['net_return']):+.2%}", f"{float(r['max_drawdown']):.2%}"] for k, r in cases]],
            step=20.6, size=9.5, accent=(1,))
        self.para(301, "滑点指买入比报价贵、卖出比报价便宜的部分。用指数点位可买小数份额的模拟忽略了真实撮合限制。"
                  "去掉收益率最高的一笔完整交易后，其他交易的复合收益为 81.55%，仅作集中度诊断。", maxlines=3)
        self.sec(368, "11    检查是否提前使用行情")
        self.para(390, "首次训练只用截至 2025 年 10 月 9 日收盘的已知答案。最新开盘收益跨 9 月 30 日至 10 月 9 日。"
                  "10 月 10 日收盘后日线进入历史，用于 11 月 7 日重训。全期初训一次、重训 12 次。", maxlines=3)
        self.para(446, "移走或替换考核行情后从头选模，9 份输出均相同。遮住当日境内价格及此后记录，"
                  "252 次盘前决定均不变。另写程序检查 32,760 条训练样本，独立复算 134 笔成交和每日资产，精确到分。", maxlines=3)
        self.sec(508, "12    结论与可复核范围")
        self.para(533, "128 天出现入场理由，20 天被风控拦下。实际持仓 107 天，空仓 145 天，最长连续空仓 8 天。"
                  "67 次买入中有 17 次包含价格条件，其中仅 8 次由它单独触发。结果来自多种规则共同作用，单靠这些计数无法分离每种规则的贡献。", maxlines=3)
        self.para(606, "早期研究曾接触考核期表现，可能影响候选思路。辅助行情来自事后保存的快照，海外名单也可能有存续偏差。"
                  "YINN、BABA 和 FXI 只用于观察风险。即使假定行情于美东 18 时可用，距盘前决策也至少有两小时，但无法核实当年的逐笔发布时间或修订。", maxlines=4)
        self.line(L, 678, R, 678)
        self.t(L, 697, "方法参考文献", 10.4, "B", TEAL)
        refs = [
            ("[1] Brock W, Lakonishok J, LeBaron B. Simple Technical Trading Rules and the Stochastic Properties of Stock",
             "Returns. Journal of Finance, 1992, 47(5), 1731-1764.", "10.1111/j.1540-6261.1992.tb04681.x"),
            ("[2] Hoerl A E, Kennard R W. Ridge Regression: Biased Estimation for Nonorthogonal Problems.",
             "Technometrics, 1970, 12(1), 55-67.", "10.1080/00401706.1970.10488634"),
            ("[3] Moody J, Saffell M. Learning to Trade via Direct Reinforcement.",
             "IEEE Transactions on Neural Networks, 2001, 12(4), 875-889.", "10.1109/72.935097")]
        for j, (line, detail, doi) in enumerate(refs):
            y = 713+j*28.2
            self.t(L, y, line, 8.85, "N", DIM)
            self.t(L+13, y+11.5, detail, 8.65, "N", DIM)
            self.t(R, y+11.5, "doi "+doi, 8.65, "N", TEAL, "right")
            self.c.linkURL("https://doi.org/"+doi, (L, H-y-14, R, H-y+8), relative=0, thickness=0)
        self.c.showPage()


def set_cjk(writer):
    """给空表单指定简体中文字体。正文仍使用嵌入的 TrueType 字体。"""
    n = NameObject
    form = writer.root_object.get("/AcroForm")
    if form is None:
        return
    form = form.get_object()
    system = DictionaryObject({n("/Registry"): TextStringObject("Adobe"),
                               n("/Ordering"): TextStringObject("GB1"), n("/Supplement"): NumberObject(4)})
    cid = DictionaryObject({n("/Type"): n("/Font"), n("/Subtype"): n("/CIDFontType0"),
                            n("/BaseFont"): n("/STSong-Light"), n("/CIDSystemInfo"): system})
    font = DictionaryObject({n("/Type"): n("/Font"), n("/Subtype"): n("/Type0"),
                             n("/BaseFont"): n("/STSong-Light"), n("/Encoding"): n("/UniGB-UCS2-H"),
                             n("/DescendantFonts"): ArrayObject([writer._add_object(cid)])})
    form["/DR"]["/Font"][n("/CJK")] = writer._add_object(font)
    default = TextStringObject("/CJK 10 Tf 0.08 0.18 0.26 rg")
    form[n("/DA")] = default
    for field in form["/Fields"]:
        field.get_object()[n("/DA")] = default


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sender", default="")
    parser.add_argument("--members", default="")
    parser.add_argument("--fonts", type=Path, default=Path("C:/Windows/Fonts"))
    parser.add_argument("--out", type=Path, default=ROOT/".cache/report.pdf")
    cfg = parser.parse_args()
    for label, file in [("Y", "msyh.ttc"), ("B", "msyhbd.ttc"), ("N", "arial.ttf")]:
        pdfmetrics.registerFont(TTFont(label, str(cfg.fonts/file), subfontIndex=0))
    stream = BytesIO()
    c = Canvas(stream, pagesize=A4, pageCompression=1, invariant=0)
    c.setTitle("创业板指数增强的滚动预测与回测")
    c.setAuthor(cfg.sender)
    c.setSubject("机器学习投资课程作业 · 题目一")
    paper = Paper(c)
    paper.overview(cfg.sender, cfg.members)
    paper.models()
    paper.validation()
    paper.performance()
    paper.limits()
    c.save()
    stream.seek(0)
    writer = PdfWriter(clone_from=PdfReader(stream))
    set_cjk(writer)
    cfg.out.parent.mkdir(exist_ok=True, parents=True)
    writer.write(cfg.out)
    print(cfg.out)


if __name__ == "__main__":
    main()
