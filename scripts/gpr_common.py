"""Geopolitical-risk (GPR) towards the USA: stage-1 risk keywords and the stage-2 LLM prompt.

Method, after Caldara & Iacoviello (2022) and Iacoviello & Tong (2026, "The AI-GPR Index"):
  1. a deliberately broad keyword filter keeps the articles that mention the USA and a risk term
     (this module's RISK_KEYWORDS; scripts/gpr_candidates.py applies it);
  2. a language model grades each surviving article 0-4 for the geopolitical risk involving the USA that
     it conveys and, in the same call, 0-4 for the sanction risk (the prompt below; scripts/score_gpr.py).
     Articles that fail stage 1 count as 0 on both.

Risk patterns are regexes over NFKC-normalised Chinese text, like ``ALIASES`` in usa_mentions.py. Every
pattern has an English translation (exported to docs/risk_keywords.csv by scripts/export_risk_keywords.py).
Keep the filter broad: it only has to avoid sending clearly irrelevant articles to the model.
"""

import re
from bisect import bisect_left

# Identifies the wording of the scale. Stored with every result; score_gpr.py refuses to mix versions.
# Bump it whenever SYSTEM / SCALE / JUDGE / the schemas change, then rescore.
PROMPT_VERSION = "gpr-v2"

# category -> [(regex, English translation), ...]
RISK_KEYWORDS: dict[str, list[tuple[str, str]]] = {
    "sanctions_trade": [
        (r"制裁", "sanctions"),
        (r"关税", "tariffs"),
        (r"出口管制", "export controls"),
        (r"实体清单", "Entity List (US export blacklist)"),
        (r"贸易战", "trade war"),
        (r"贸易摩擦", "trade friction / trade dispute"),
        (r"贸易保护主义|贸易壁垒", "protectionism / trade barriers"),
        (r"脱钩|断供", "decoupling / cutting off supply"),
        (r"封锁|禁运", "blockade / embargo"),
        (r"禁令", "ban / prohibition"),
        (r"反倾销|反补贴|双反", "anti-dumping / countervailing duties"),
        (r"301调查|301条款", "Section 301 investigation"),
        (r"长臂管辖", "long-arm jurisdiction"),
        (r"黑名单|冻结资产", "blacklist / asset freeze"),
    ],
    "military_security": [
        (r"战争", "war"),
        (r"军事", "military"),
        (r"军演|演习", "military exercise / drill"),
        (r"航母|航空母舰", "aircraft carrier"),
        (r"台海|台湾海峡", "Taiwan Strait"),
        (r"南海", "South China Sea"),
        (r"导弹|核武|核威慑", "missiles / nuclear weapons / nuclear deterrence"),
        (r"冲突", "conflict / clash"),
        (r"军售|军备", "arms sales / armaments"),
        (r"驻军|轰炸|空袭", "troop deployment / bombing / air strike"),
        (r"战略竞争|战略遏制", "strategic competition / strategic containment"),
        (r"间谍|窃密", "espionage / theft of secrets"),
    ],
    "tension_diplomacy": [
        (r"对抗", "confrontation"),
        (r"遏制|围堵", "containment"),
        (r"打压", "suppression / crackdown (on China)"),
        (r"施压", "pressure"),
        (r"威胁", "threat"),
        (r"干涉|干预|内政", "interference / intervention / internal affairs"),
        (r"摩擦|分歧", "friction / differences"),
        (r"(?:局势|关系|形势)紧张|紧张(?:局势|关系|形势)", "tense situation / strained relations"),
        (r"冷战", "Cold War"),
        (r"霸权|霸凌|霸道", "hegemony / bullying"),
        (r"挑衅|抹黑|敌视", "provocation / smearing / hostility"),
        (r"单边主义", "unilateralism"),
        (r"强烈不满|严正交涉|坚决反对|严正立场", "strong dissatisfaction / representations / firm opposition"),
    ],
    "financial": [
        (r"汇率操纵", "currency manipulation"),
        (r"美元霸权", "dollar hegemony"),
        (r"金融战|货币战争|金融制裁", "financial war / currency war / financial sanctions"),
        (r"债务上限|债务违约|主权债务", "debt ceiling / default / sovereign debt"),
    ],
    "cyber_tech": [
        (r"网络攻击|黑客|网络间谍", "cyber attack / hackers / cyber espionage"),
        (r"芯片禁令|芯片封锁|技术封锁", "chip ban / chip blockade / technology blockade"),
        (r"国家安全审查|安全审查", "national security review"),
    ],
}

RISK_PATTERNS: dict[str, re.Pattern[str]] = {
    cat: re.compile("|".join(f"(?:{p})" for p, _ in kws)) for cat, kws in RISK_KEYWORDS.items()
}
RISK_ALL = re.compile("|".join(f"(?:{p})" for kws in RISK_KEYWORDS.values() for p, _ in kws))


def risk_hits(content: str, usa_spans: list[tuple[int, int]], proximity: int = 100) -> dict:
    """Stage-1 verdict for already NFKC-normalised ``content`` and its USA-entity spans.

    Returns ``{"any": bool, "near": bool, "categories": [...], "keywords": [...]}``: ``any`` is True if any
    risk keyword occurs; ``near`` if one lies within ``proximity`` characters of a USA mention (as in the
    Caldara-Iacoviello proximity rule). ``categories``/``keywords`` list what was found (all hits).
    """
    spans = [(m.start(), m.end(), m.group()) for m in RISK_ALL.finditer(content)]
    if not spans:
        return {"any": False, "near": False, "categories": [], "keywords": []}
    starts = sorted(a for a, _ in usa_spans)
    near = False
    for a, b, _ in spans:
        i = bisect_left(starts, a - proximity)  # first USA mention starting at or after (a - proximity)
        if i < len(starts) and starts[i] <= b + proximity:
            near = True
            break
    cats = [c for c, p in RISK_PATTERNS.items() if p.search(content)]
    return {"any": True, "near": near, "categories": cats, "keywords": sorted({k for _, _, k in spans})}


# ----------------------------------------------------------------------------------------------
# Stage 2: LLM prompt

SYSTEM = (
    "You are an expert analyst of Chinese state media and of geopolitical risk, in particular China-US "
    "relations, sanctions, trade and security. You grade the geopolitical risk and the sanction risk involving "
    "the United States that an article conveys."
)

CATEGORIES = ["sanctions_trade", "military_security", "tension_diplomacy", "financial", "cyber_tech", "other", "none"]

SCALE = """0 = no geopolitical risk involving the United States: the US is incidental or the article is about routine cooperation, culture, sport, business as usual or events unrelated to tension or conflict
1 = minor: mild disagreement, critical rhetoric or low-level friction involving the US; no concrete measure
2 = moderate: concrete disputes or threats involving the US, such as tariff or sanction threats, investigations, trade or technology frictions, diplomatic protests, or accusations of interference
3 = high: implemented or escalating measures involving the US, such as new sanctions, tariffs or export controls in force, a major military build-up or confrontation, a serious diplomatic crisis, or a breakdown of talks
4 = severe: imminent or active armed conflict involving the US, or the risk of one, such as a direct military confrontation, a war the US is waging or a nuclear threat"""

SANCTION_SCALE = """0 = no sanctions content involving the United States (sanctions, tariffs, export controls, entity or blacklist listings, embargoes, asset freezes, investigations or bans used as economic coercion)
1 = mention: sanctions or similar measures are discussed in passing, in the background, or only as criticism of the principle
2 = threatened: sanctions or similar measures are threatened, proposed, under investigation or under negotiation (e.g. a tariff threat, a bill, a probe, a warning of retaliation)
3 = imposed: new measures involving the US are announced or take effect, or retaliatory measures are imposed in response
4 = sweeping or escalating: broad or rapidly escalating measures, such as a tariff war, wide export controls on a sector, sanctions on major firms, banks or a whole country, or measures with global spillover"""

JUDGE = (
    "Grade the geopolitical risk that the article conveys, as an economic, commercial, financial, sanctions and "
    "security matter, for situations involving the United States (its government, leaders, institutions, companies and "
    "policies, and references such as 美方, 白宫, 华盛顿, 美联储, 国会) as a counterpart of China or of other countries. "
    "The risk need not involve China: US sanctions or military action against a third country, a threat to the US "
    "or to US forces, or tension between the US and its allies all count. "
    "Grade the risk the article describes or implies, not whether the news is good or bad for China, and ignore the "
    "keywords themselves: an article that only mentions a word like war, sanctions or threat in another context (a "
    "history lesson, a film, a game, an unrelated country) scores 0. A US official, scholar or company praising China, "
    "or describing China's success, does not by itself convey geopolitical risk (score 0). Risk between other countries "
    "scores 0 unless the US is directly involved. The sanction scale applies the same rules to sanctions and "
    "similar measures: the US may be the one imposing them, the target, or a party to the retaliation; sanctions "
    "between other countries score 0 unless the US is directly involved."
)

_PROMPT = """Read the following People's Daily article excerpt and grade two things about the United States: the geopolitical risk it conveys ("score") and the sanction risk it conveys ("sanction_score").

Geopolitical risk scale:
{scale}

Sanction risk scale (sanctions are a form of geopolitical risk, so a sanction score above 0 normally comes with a geopolitical score above 0):
{sanction_scale}

{judge} {{reply}}

Title: {{title}}

Excerpt:
{{text}}""".format(scale=SCALE, sanction_scale=SANCTION_SCALE, judge=JUDGE)

_REPLY_WITH_REASON = ('Reply as JSON with "score" (integer 0-4), "sanction_score" (integer 0-4), "category" (the main kind of risk: one of '
                      + ", ".join(f'"{c}"' for c in CATEGORIES) + ') and "reason" (at most 20 words, in English).')
_REPLY_SCORE_ONLY = 'Reply as JSON with "score" (integer 0-4) and "sanction_score" (integer 0-4) only.'

SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "integer", "minimum": 0, "maximum": 4},
        "sanction_score": {"type": "integer", "minimum": 0, "maximum": 4},
        "category": {"type": "string", "enum": CATEGORIES},
        "reason": {"type": "string"},
    },
    "required": ["score", "sanction_score", "category", "reason"],
}
SCHEMA_SCORE_ONLY = {
    "type": "object",
    "properties": {"score": {"type": "integer", "minimum": 0, "maximum": 4},
                   "sanction_score": {"type": "integer", "minimum": 0, "maximum": 4}},
    "required": ["score", "sanction_score"],
}


def build_messages(title: str, text: str, with_reason: bool = True) -> list[dict]:
    """Chat messages asking for 0-4 geopolitical-risk and sanction-risk scores (and optionally a category and a reason)."""
    reply = _REPLY_WITH_REASON if with_reason else _REPLY_SCORE_ONLY
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": _PROMPT.format(reply=reply, title=title, text=text)},
    ]
