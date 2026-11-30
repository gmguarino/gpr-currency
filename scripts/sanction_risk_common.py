"""R^US: China's perceived risk of being sanctioned by the US and its allies, as conveyed by People's Daily.

Indicator (per month or week t; D_t = all articles, S_t = relevant articles):
  tau_a  = threat/3 in {0, 1/3, 2/3, 1}, multiplied by lambda for third-country-lesson articles
  v_a    = max type weight x scope multiplier (weights below, kept in code so they change without rescoring)
  F_t    = sum tau_a / |D_t|           I_t = sum tau_a v_a / sum tau_a
  P_t    = 1 - exp(-kappa F_t)         R_t = P_t x I_t
  R^fin_t: the same restricted to financial measures (financial_freeze, financial_blocking).

The model only classifies the measures an article describes (this module's prompt); it never grades the harm.
No parameter of any currency model enters the index. Weights and the threat mapping live here, in code.
Aggregation: scripts/sanction_risk_aggregates.py. Scoring: scripts/score_sanction_risk.py.
"""

import re

from gpr_common import RISK_KEYWORDS

# Identifies the wording of the prompt/schema. Stored with every result; score_sanction_risk.py refuses to mix versions.
# Bump it whenever SYSTEM / TASK / RULES / the schemas change, then rescore (move old sanction_risk_* results aside).
SANCTION_RISK_PROMPT_VERSION = "srus-v1"

# ----------------------------------------------------------------------------------------------
# Weights (code, not prompt)

THREAT_TO_TAU = {0: 0.0, 1: 1 / 3, 2: 2 / 3, 3: 1.0}

TYPES = ["financial_freeze", "financial_blocking", "tech_export", "investment", "tariff", "individual", "other"]
TYPE_WEIGHT = {"financial_freeze": 1.0, "financial_blocking": 0.8, "tech_export": 0.5, "investment": 0.4,
               "tariff": 0.3, "individual": 0.1, "other": 0.1}
FIN_TYPES = frozenset({"financial_freeze", "financial_blocking"})

SCOPES = ["firm", "sector", "economy"]
SCOPE_MULT = {"firm": 0.5, "sector": 0.8, "economy": 1.0}
DEFAULT_SCOPE = "economy"  # used when the scope is missing or unreadable

SANCTIONERS = ["us", "us_ally", "other"]
TARGETS = ["china", "china_camp", "third_country", "none"]
# targets that enter R^US (articles flagged third_country_lesson enter whatever their target)
DIRECT_TARGETS = frozenset({"china", "china_camp"})


def tau(threat: int) -> float:
    """Perceived threat in [0, 1] from the 0-3 level."""
    return THREAT_TO_TAU[int(threat)]


def _scope_mult(scope: str | None, use_scope: bool) -> float:
    return SCOPE_MULT.get(scope or DEFAULT_SCOPE, SCOPE_MULT[DEFAULT_SCOPE]) if use_scope else 1.0


def severity(types: list[str], scope: str | None, use_scope: bool = True) -> float:
    """Severity of the measure: the largest weight among its types x scope multiplier (0 if no type)."""
    w = max((TYPE_WEIGHT.get(t, 0.0) for t in types), default=0.0)
    return w * _scope_mult(scope, use_scope)


def fin_severity(types: list[str], scope: str | None, use_scope: bool = True) -> float:
    """Same as ``severity`` but only financial types count (0 if the article has none)."""
    w = max((TYPE_WEIGHT[t] for t in types if t in FIN_TYPES), default=0.0)
    return w * _scope_mult(scope, use_scope)


# ----------------------------------------------------------------------------------------------
# Stage 1 (scripts/sanction_risk_candidates.py): an article is a candidate if it mentions a sanctioner (any tracked USA
# entity, or an alias below) AND contains a sanction keyword anywhere (no proximity rule). Broad on purpose: the model
# removes the false positives. Every pattern has an English translation (docs/sanction_risk_keywords.csv).

# Allies as sanctioners. Kept apart from usa_mentions.ALIASES on purpose: ALIASES feed the monthly counts and the
# articles_any_usa denominator of the GPR indices, which must not change.
SANCTIONER_ALIASES: dict[str, list[tuple[str, str]]] = {
    "eu": [
        (r"欧盟|欧洲联盟", "European Union"),
        (r"欧洲议会", "European Parliament"),
        (r"欧委会|欧盟委员会", "European Commission"),
        (r"布鲁塞尔", "Brussels (metonym for the EU)"),
    ],
    "west": [
        (r"西方(?:国家|世界|各国|国|媒体|列强|政客|政府|势力|阵营|社会|七国|盟友|大国|舆论|制裁|反华|企业|公司|银行|金融)",
         "the West (Western countries / bloc / media / governments / sanctions / firms)"),
        (r"欧美|美欧", "Europe and America / the Euro-American bloc"),
        (r"七国集团|G7", "G7"),
        (r"北约|北大西洋公约组织", "NATO"),
    ],
}

# Sanction terms beyond RISK_KEYWORDS["sanctions_trade"] and ["financial"] (which are reused as they are).
EXTRA_SANCTION_KEYWORDS: list[tuple[str, str]] = [
    (r"冻结.{0,10}(?:储备|资产|资金|账户)|(?:储备|资产|资金|账户).{0,6}冻结", "freeze of reserves / assets / accounts"),
    (r"SWIFT|环球银行金融电信协会", "SWIFT"),
    (r"次级制裁|二级制裁", "secondary sanctions"),
    (r"经济胁迫|经济制裁", "economic coercion / economic sanctions"),
    (r"摘牌", "delisting (of Chinese firms from US exchanges)"),
    (r"投资限制|投资审查|外国投资委员会|CFIUS", "investment restrictions / screening / CFIUS"),
    (r"限制清单|管制清单|未经核实清单|军事最终用户", "restricted-party lists (incl. Unverified List, military end-user list)"),
    (r"关税(?:战|升级)|加征|惩罚性", "tariff war / additional (punitive) duties"),
]


def _compile(patterns: list[str]) -> re.Pattern[str]:
    return re.compile("|".join(f"(?:{p})" for p in patterns))


def sanction_keywords() -> list[tuple[str, str]]:
    """All stage-1 sanction patterns with their English translation."""
    return [*RISK_KEYWORDS["sanctions_trade"], *RISK_KEYWORDS["financial"], *EXTRA_SANCTION_KEYWORDS]


SANCTION_ALL = _compile([p for p, _ in sanction_keywords()])
SANCTIONER_PATTERNS: dict[str, re.Pattern[str]] = {k: _compile([p for p, _ in v]) for k, v in SANCTIONER_ALIASES.items()}


# ----------------------------------------------------------------------------------------------
# Stage 2: LLM prompt

SYSTEM = (
    "You are an expert analyst of Chinese state media and of Western economic sanctions against China. You read "
    "People's Daily articles and record, as data, what they say about sanctions and similar coercive measures "
    "imposed by the United States or its allies on China. You classify the measures described; you do not judge "
    "how damaging they are."
)

TASK = """Read the following People's Daily article excerpt and fill in the fields below.

relevant: true if the article concerns sanctions or similar coercive measures (sanctions, asset freezes, SWIFT or banking restrictions, export controls, Entity List and other blacklists, investment bans or delistings, tariffs, trade-remedy duties, secondary sanctions, long-arm jurisdiction) imposed or threatened by the United States or its allies (EU, UK, Japan, Australia, Canada, South Korea, NATO members, G7) AND whose target is China, Chinese entities (firms, banks, officials, individuals, Hong Kong) or the China camp (Russia, Iran, North Korea, Belarus and others presented as being in the same bloc as China), OR a third-country lesson (see below). Otherwise false, and the remaining fields take their empty values (sanctioner "other", target "none", threat 0, types [], scope "economy", both flags false).

sanctioner: "us", "us_ally" (allies acting without the US, or jointly with it) or "other".

target: "china" (China, Chinese entities, Hong Kong), "china_camp" (Russia, Iran, North Korea etc. as part of the same camp), "third_country" (any other country) or "none". Chinese counter-measures (反制裁, 反外国制裁法, 不可靠实体清单, export controls imposed by China) are not measures against China: when they are the subject, set target "none" and relevant false.

threat (integer 0-3): how strongly the article conveys that China or Chinese entities are or will be hit:
0 = historical or retrospective, or sanctions on others with no implication for China
1 = generic mention or condemnation of US sanctions or long-arm jurisdiction in principle (e.g. 反对单边制裁)
2 = explicit threat, proposal, bill, investigation or warning of measures against China or Chinese entities
3 = new measures against China or Chinese entities announced, taking effect, or described as imminent

types: every type of measure that applies, from
"financial_freeze" (freeze of reserves or assets, SWIFT cut-off),
"financial_blocking" (blocking sanctions on major banks, secondary sanctions on banks),
"tech_export" (export controls, Entity List, chip bans),
"investment" (investment bans, delistings, military-company lists),
"tariff" (tariffs, anti-dumping and countervailing duties),
"individual" (sanctions on officials, individuals or small firms),
"other". Empty list if none.

scope: "firm", "sector" or "economy" (economy-wide), by how widely the measure applies.

third_country_lesson: true if sanctions on a third country (e.g. the 2022 freeze of Russian reserves) are explicitly linked by the article to China's own exposure or vulnerability; such an article is also relevant, with target "third_country". When this is true, threat, types and scope describe the measure reported on the third country (a new freeze on Russia taking effect: threat 3, "financial_freeze", "economy"). False otherwise.

impact_downplayed: true if the article says the sanctions are futile, harmless or will fail."""

RULES = """Rules:
1. Classify the type and the strength of the measure, never the article's own assessment of the harm. The amount of damage the article claims or denies has no bearing on threat, types or scope.
2. Articles about China's responses (人民币国际化, 去美元化, 自主可控, self-reliance in technology, reserve diversification) do not raise threat or types unless they describe a specific US or allied measure or threat; if they do not, set relevant false.
3. Count only measures aimed at China or at the China camp (or a third-country lesson). Sanctions between other countries, or US sanctions on a country with no link to China, are not relevant.
4. Ignore the keywords themselves: a word like 制裁 in a historical, film or unrelated context gives relevant false.
5. Trade-remedy duties (anti-dumping, countervailing) on Chinese goods count as the type "tariff"."""

_PROMPT = TASK + "\n\n" + RULES + "\n\n{reply}\n\nTitle: {title}\n\nExcerpt:\n{text}"

_REPLY_WITH_REASON = ('Reply as JSON with "relevant", "sanctioner", "target", "threat", "types", "scope", "third_country_lesson", '
                      '"impact_downplayed" and "reason" (at most 20 words, in English).')
_REPLY_SCORE_ONLY = ('Reply as JSON with "relevant", "sanctioner", "target", "threat", "types", "scope", "third_country_lesson" '
                     'and "impact_downplayed" only.')

_PROPS = {
    "relevant": {"type": "boolean"},
    "sanctioner": {"type": "string", "enum": SANCTIONERS},
    "target": {"type": "string", "enum": TARGETS},
    "threat": {"type": "integer", "minimum": 0, "maximum": 3},
    "types": {"type": "array", "items": {"type": "string", "enum": TYPES}},
    "scope": {"type": "string", "enum": SCOPES},
    "third_country_lesson": {"type": "boolean"},
    "impact_downplayed": {"type": "boolean"},
}
SCHEMA = {
    "type": "object",
    "properties": {**_PROPS, "reason": {"type": "string"}},
    "required": [*_PROPS, "reason"],
}
SCHEMA_SCORE_ONLY = {"type": "object", "properties": _PROPS, "required": list(_PROPS)}


def build_messages(title: str, text: str, with_reason: bool = True) -> list[dict]:
    """Chat messages asking for the structured sanction-risk classification."""
    reply = _REPLY_WITH_REASON if with_reason else _REPLY_SCORE_ONLY
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": _PROMPT.format(reply=reply, title=title, text=text)},
    ]
