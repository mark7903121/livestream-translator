"""Pure text guards shared by the draft, correction and translation steps:
repeat hallucinations, laughter, leftover Simplified Chinese and
unfinished fragments. No models, no I/O."""
import re

from glossary import POST_REPLACE, PRE_REPLACE

# --- repeats ---------------------------------------------------------------

_SEP = r"[\s,，、.。!！?？~～…·]"
_NOSEP = r"[^\s,，、.。!！?？~～…·]"
# A unit of 1-12 characters (shortest first) said 4+ times in a row.
_REPEAT_RE = re.compile(
    rf"({_NOSEP}(?:.{{0,10}}?{_NOSEP})??)(?:{_SEP}*\1){{3,}}", re.I)
# Laughter and interjections people really do repeat: kept, only capped.
_NATURAL_CHARS = frozenset(
    "하히헤호네예넵응어아오와우음야嗯啊哦喔哈呵嘿嘻好對对是笑欸耶"
    "はへふあいうえおんハヘフアオンー"
    "흐크큭킥키후으에엉흑꺄왜뭐라나다빠뚜짠ひほわやねらるヒホワラル"
    "哇呀噢唉呃咦噗嗚呜喂啦嗨不快走來来等謝谢拜掰沒没")
# Korean ones match with a polite 요 as well. Left out on purpose: 감사합니다,
# ありがとう, "thank you", which recognizers loop on silence.
_NATURAL_WORDS = frozenset(
    ("아니", "맞아", "진짜", "그래", "はい", "うん", "いや", "ハイ", "yes",
     "yeah", "no", "oh", "ok", "ha", "he", "hey", "la", "na", "hi", "bye",
     "wow", "go",
     "안녕", "잠깐", "잠깐만", "빨리", "좋아", "사랑해", "고마워", "미안",
     "미안해", "제발", "그만", "가자", "대박", "최고", "안 돼", "안돼",
     "하지 마", "하지마", "어떡해", "예뻐", "귀여워", "화이팅", "파이팅",
     "축하해", "앙코르",
     "そう", "だめ", "ダメ", "待って", "まって", "やばい", "ヤバい", "かわいい",
     "可愛い", "すごい", "ねえ", "まあ", "よし", "いえ", "やだ", "がんばれ",
     "頑張れ", "大好き", "アンコール", "はっ",
     "ah", "eh", "uh", "ooh", "ho", "da", "ba", "doo", "boom", "okay", "wait",
     "stop", "please", "what", "why", "yay", "baby", "run", "come",
     "加油", "不要", "不是", "沒有", "可以", "拜託", "快點", "安可", "可愛",
     "沒錯", "是的", "好的", "好吃", "等一下", "喜歡"))
# Names and titles get chanted; a longer run is a recognizer stuck on its
# own prompt.
_NAMES = frozenset(term.lower() for pair in (*PRE_REPLACE, *POST_REPLACE)
                   for term in pair)
_CHANT_MAX = 8
# 두근두근, ドキドキ, きらきら are doubled words already: two or three of them
# in a row are 4-6 units.
_DOUBLING_RE = re.compile("[가-힣ぁ-ゖァ-ヺー]{2}")
_DOUBLING_MAX = 6
_CAP_CHAR = 5   # ㅋㅋㅋㅋㅋ, 哈哈哈哈哈, wwwww
_CAP_WORD = 3   # below the 4 that has_speech_text() calls gibberish
_WHOLE_SHARE = 0.8  # this much of a sentence is one repeat: nothing usable

# Also "ahahaha", "아하하하", "hahahah".
_LAUGH_RE = re.compile(
    r"[aあ아푸]?(?:(?:h[ae]|[ㅋㅎ哈呵嘿嘻笑하히헤호흐크킥はハwｗ])"
    r"[\s!！.。,，~～…]*){3,}h?", re.I)


def _letters(text):
    return sum(ch.isalnum() for ch in text)


def _is_natural(unit):
    if len(unit) == 1:
        return (unit in _NATURAL_CHARS or "\u3131" <= unit <= "\u3163"
                or "a" <= unit.lower() <= "z" or unit in "ｗＷ")
    return unit.lower().removesuffix("요") in _NATURAL_WORDS


def collapse_repeats(text, keep=False):
    """Fold hallucinated repeats inside a sentence ("很很很很很好" -> "很好")
    and cap laughter. "" when the sentence is little else than a repeat
    ("拿击击击击击击"): the caller must not show it. keep=True returns the
    folded text even then, for a translation whose source repeats itself."""
    folded = 0

    def fold(match):
        nonlocal folded
        run, unit = match.group(0), match.group(1)
        if unit.isdigit():  # 1000000 is a number, not a stutter
            return run
        count = len(re.findall(re.escape(unit), run, re.I))
        contiguous = len(run) == count * len(unit)
        words = re.split(f"{_SEP}+", run.lower())
        doubled = len(words) > 1 and set(words) == {unit.lower() * 2}
        if doubled and len(words) < 5:
            return run  # "謝謝，謝謝，謝謝" is one word three times, not 謝 x 6
        if (_is_natural(unit)
                or (contiguous and count <= _DOUBLING_MAX
                    and _DOUBLING_RE.fullmatch(unit))
                or (count <= _CHANT_MAX and unit.lower() in _NAMES)):
            cap = _CAP_CHAR if len(unit) == 1 else _CAP_WORD
            if count <= cap:
                return run
            return re.match(rf"(?:{re.escape(unit)}{_SEP}*){{{cap}}}",
                            run, re.I).group(0).rstrip(" ,，、")
        if count < (4 if contiguous and len(unit) > 1 else 5):
            return run
        folded += _letters(run)
        return unit * 2 if doubled else unit

    out = _REPEAT_RE.sub(fold, text)
    if folded and not keep and folded >= _WHOLE_SHARE * _letters(text):
        return ""
    return out


def is_laughter(text):
    """The whole text is laughter; no translation model needed."""
    return bool(_LAUGH_RE.fullmatch(text.strip()))


# --- Simplified -> Traditional ---------------------------------------------

# "SimplifiedTraditional" pairs of frequent subtitle characters. Only
# characters that Traditional text does not use itself; the ambiguous ones
# (里 后 干 准 系 ...) are handled by context below, or left alone
# (面 只 台 松 朴 姜 采 ...): a missed one is better than a wrong one.
_S2T_PAIRS = """
击擊 这這 个個 们們 么麼 为為 还還 没沒 说說 话話 听聽 见見 过過 时時 现現
来來 对對 开開 关關 让讓 给給 谁誰 吗嗎 妈媽 吓嚇 虫蟲 万萬 与與 无無 乐樂
书書 会會 号號 国國 学學 体體 点點 声聲 胜勝 坏壞 怀懷 从從 众眾 伤傷 优優
伟偉 传傳 儿兒 兴興 养養 内內 写寫 军軍 决決 况況 冻凍 净淨 凉涼 减減 则則
刚剛 创創 剧劇 剑劍 办辦 务務 动動 励勵 劲勁 势勢 区區 医醫 华華 协協 单單
卖賣 卫衛 却卻 厅廳 厉厲 压壓 参參 双雙 变變 叶葉 启啟 员員 响響 喷噴 团團
园園 围圍 图圖 圆圓 圣聖 场場 块塊 坚堅 墙牆 壮壯 处處 备備 够夠 头頭 奋奮
奖獎 妆妝 孙孫 宝寶 实實 宽寬 宾賓 寻尋 导導 寿壽 将將 尔爾 尝嘗 层層 届屆
岁歲 岛島 带帶 帮幫 帅帥 师師 广廣 庆慶 应應 废廢 异異 弃棄 张張 弹彈 强強
归歸 录錄 忆憶 态態 总總 恋戀 恶惡 恼惱 惊驚 惨慘 惯慣 愿願 懒懶 戏戲 战戰
户戶 扫掃 扬揚 抢搶 护護 报報 担擔 择擇 挂掛 挤擠 挥揮 损損 换換 摄攝 摆擺
摇搖 数數 断斷 旧舊 显顯 晓曉 暂暫 术術 机機 杀殺 杂雜 权權 条條 杨楊 极極
构構 树樹 样樣 桥橋 梦夢 检檢 楼樓 欢歡 欧歐 毕畢 气氣 汉漢 汤湯 沟溝 泪淚
洁潔 浅淺 测測 浓濃 润潤 涨漲 温溫 湾灣 湿濕 满滿 滚滾 灯燈 灵靈 烂爛 烦煩
烧燒 热熱 爱愛 爷爺 牵牽 独獨 猪豬 猫貓 献獻 环環 电電 画畫 疗療 疯瘋 痒癢
盖蓋 盘盤 码碼 确確 礼禮 离離 称稱 稳穩 竞競 笔筆 简簡 类類 紧緊 红紅 约約
级級 纪紀 纯純 纸紙 线線 练練 组組 细細 终終 经經 结結 绕繞 络絡 绝絕 统統
继繼 续續 绪緒 维維 绿綠 编編 缘緣 缩縮 网網 罗羅 罚罰 职職 联聯 聪聰 肤膚
脑腦 脚腳 脱脫 脸臉 腻膩 艺藝 节節 苏蘇 苹蘋 荣榮 药藥 获獲 营營 萨薩 蓝藍
虑慮 虽雖 补補 装裝 观觀 规規 视視 觉覺 览覽 触觸 计計 订訂 认認 讨討 训訓
议議 记記 讲講 许許 论論 设設 访訪 证證 评評 识識 诉訴 词詞 试試 诗詩 诚誠
询詢 该該 详詳 语語 误誤 请請 读讀 课課 调調 谈談 谊誼 谜謎 谢謝 贝貝 负負
责責 败敗 货貨 质質 贴貼 贵貴 费費 资資 赏賞 赛賽 赢贏 赶趕 跃躍 踪蹤 车車
转轉 轮輪 软軟 轻輕 较較 载載 辆輛 输輸 边邊 达達 运運 进進 远遠 连連 迟遲
适適 选選 递遞 遗遺 郑鄭 酱醬 针針 钟鐘 钱錢 铁鐵 铃鈴 银銀 错錯 键鍵 镜鏡
长長 门門 问問 闭閉 间間 闹鬧 闻聞 阳陽 阴陰 阵陣 阶階 际際 陆陸 险險 随隨
隐隱 难難 韩韓 页頁 顶頂 项項 顺順 须須 预預 领領 频頻 题題 颜顏 额額 风風
飞飛 饭飯 饮飲 饰飾 饱飽 饼餅 饿餓 馆館 马馬 骂罵 验驗 骑騎 骗騙 鱼魚 鲜鮮
鸟鳥 鸡雞 鸭鴨 麦麥 黄黃 齐齊 龙龍 丢丟 两兩 严嚴 丧喪 临臨 丽麗 举舉 义義
乌烏 习習 乡鄉 买買 乱亂 争爭 亏虧 亚亞 产產 亲親 亿億 仅僅 仪儀 价價 伞傘
侧側 俩倆 倾傾 储儲 呜嗚 哟喲 啰囉 奥奧 挡擋 捡撿 档檔 毁毀 灭滅 牺犧 积積
缓緩 肠腸 胆膽 荐薦 蛮蠻 袜襪 裤褲 谱譜 赖賴 赚賺 赠贈 辈輩 辞辭 迹跡 锁鎖
锅鍋 镇鎮 闪閃 闲閒 阅閱 队隊 陈陳 雾霧 静靜 顾顧 飘飄 馋饞 齿齒 丝絲 别別
夹夾 着著 晒曬 译譯 释釋
当當 东東 专專 种種 业業 绍紹 状狀 诞誕 谅諒 颁頒 颗顆 辑輯 娱娛 拥擁 龄齡 购購
标標 灿燦 颖穎 贺賀 讯訊 财財 谓謂 织織 绩績 纳納 顿頓 骄驕 钢鋼 闷悶 辉輝 农農
劳勞 妇婦 宁寧 币幣 库庫 彻徹 忧憂 怜憐 弯彎 扑撲 残殘 渐漸 灾災 烛燭 犹猶 畅暢
盐鹽 监監 础礎 穷窮 窝窩 腾騰 艳艷 莱萊 虾蝦 谎謊 谦謙 赵趙 践踐 邮郵 铺鋪 闯闖
阔闊 饥飢 驾駕 鹅鵝 刘劉 吴吳 兰蘭 属屬 宫宮 宠寵 晕暈 扰擾 罢罷 叹嘆 坛壇 夺奪
敌敵 撑撐 拨撥 栏欄 潜潛 玛瑪 纹紋 绘繪 凯凱 伪偽 侠俠 饺餃 颤顫 绑綁 缝縫 厕廁
审審 寝寢 胶膠 账帳 帐帳 钥鑰 贪貪 轰轟 韵韻 炼煉 滨濱 凤鳳 庙廟 娇嬌 恳懇 惧懼
"""
_S2T = {ord(pair[0]): pair[1] for pair in _S2T_PAIRS.split()}

# Applied in order, after the table above (so contexts are Traditional).
# Known gaps, accepted on purpose: 後 stays 后 in 天后 unless a number of
# days precedes it; 发 is 髮 only next to the hair words listed; 干 is
# converted only in the listed words (干涉/干擾/若干 are already right).
_S2T_CONTEXT = [(re.compile(pattern), repl) for pattern, repl in (
    (r"(?<=[這那哪家心手夜城水眼嘴懷頭車屋店山間包袋箱校夢歌片界戲])"
     r"里(?![程長民鄰弄])"
     r"|(?<![公英海千百萬十])里(?=[面頭邊])", "裡"),
    (r"(?<![皇太王影天歌視母封蜂])后(?![妃冠羿里])"
     r"|(?<=[一二三四五六七八九十幾兩0-9今明]天)后", "後"),
    # Not 隊長发了, 經理发, 獎金发: those are 發.
    (r"(?<![隊部團會校社店市成增生經助代管獎現資][長理金])"
     r"(?<=[頭長短染金黑捲卷剪理洗假白])发(?![育展放現生])"
     r"|发(?=[型色夾帶箍際質廊飾蠟])", "髮"),
    ("发", "發"),
    (r"(?<![若相])干(?=[嘛什活掉部得勁架])|(?<=[能骨])干(?![涉擾預係])", "幹"),
    (r"(?<![若相])干(?=[杯淨燥脆冰洗糧])|(?<=[餅吹晾擦烘肉曬萄])干", "乾"),
    (r"(?<!茶)几(?!淨)", "幾"),
    (r"(?<![批核獲])准(?=[備時確])|(?<=[標瞄精水基])准(?!許)", "準"),
    (r"(?<!相)關系(?![統列])", "關係"),
    (r"聯系(?![統列])", "聯繫"),
    ("游戲", "遊戲"), ("旅游", "旅遊"),
    (r"放松(?![鼠果樹])", "放鬆"), ("輕松", "輕鬆"),
    ("計划", "計劃"), ("規划", "規劃"),
    (r"(?<![宿校])舍不得", "捨不得"), ("丰富", "豐富"),
    ("收獲", "收穫"), (r"(?<=一見)鐘(?=情)|(?<=情有獨)鐘", "鍾"),
    ("由于", "由於"), ("于是", "於是"), (r"(?<=[對關終至屬基])于", "於"),
    (r"复(?=[雜制習印數])|(?<=重)复", "複"), ("复", "復"),
    ("複制", "複製"), (r"(?<![限強控體機])制作(?![用業息為])", "製作"),
    (r"尽(?=[管量快早])", "儘"), ("尽", "盡"),
    (r"(?<=[日月農])历(?!史)", "曆"), ("历", "歷"),
    (r"(?<=[心內肝腎])脏", "臟"), ("脏", "髒"),
    (r"冲(?=[澡洗泡水])", "沖"), ("冲", "衝"),
    (r"(?<![稱點])赞(?=[助成同])", "贊"), ("赞", "讚"),
    (r"(?<=[標書])签", "籤"), ("签", "簽"),
    (r"(?<!拮)据", "據"),
)]


def to_traditional(text):
    """Turn Simplified characters a model let slip into Traditional ones."""
    out = text.translate(_S2T)
    for pattern, repl in _S2T_CONTEXT:
        out = pattern.sub(repl, out)
    return out


# --- unfinished fragments --------------------------------------------------

# Connective endings after which a sentence normally goes on. A trailing
# period says nothing (SenseVoice puts one after nearly everything), but a
# question or exclamation mark does. A bare number still lacks its counter.
_UNFINISHED_RE = {
    "ko": re.compile(
        r"(?:니까|는데|은데|인데|지만|면서|려고|[어아해라여와가]서|거나|든지"
        r"|때문에|그리고|그래서|근데|(?<![최광창사경보])고"
        r"|(?<![라장화냉측])면|\d)$"),
    # Not こんにちは, こんばんは, ありがと, ちょっと, ずっと.
    "ja": re.compile(r"(?:けど|けれど|から|ので|のに|たら|て|で|が|を|に"
                     r"|(?<![がっ])と|(?<!んにち)(?<!んばん)は|\d)$"),
    "en": re.compile(r"\b(?:and|but|or|so|because|if|when|the|a|an|to|of"
                     r"|with|my|your)$", re.I),
}


def looks_unfinished(text, lang):
    """True when the sentence clearly goes on after this fragment."""
    pattern = _UNFINISHED_RE.get(lang)
    bare = text.rstrip(" .。,，、…~～")
    return bool(pattern and bare and pattern.search(bare))


def join_fragments(first, second, lang):
    glue = "" if lang == "ja" else " "
    return first.rstrip(" .。,，、…~～") + glue + second.lstrip()
