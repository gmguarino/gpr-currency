import argparse
import json
import math

import numpy as np
import pandas as pd
import pytest

import download_ai_gpr as gpr
import grade_sanction_risk as gr
import sanction_risk_aggregates as agg
import sanction_risk_common as c
import sanction_risk_label_sample as ls
import score_sanction_risk as sc


def row(i, date, threat, types="", scope="economy", target="china", lesson=False, relevant=True):
    return {"article_id": i, "date": date, "relevant": relevant, "sanctioner": "us", "target": target, "threat": threat,
            "types": types, "scope": scope, "third_country_lesson": lesson, "impact_downplayed": False, "reason": ""}


def agg_month(rows, totals, kappa=1.0, lam=0.5, use_scope=True):
    df = pd.DataFrame(rows)
    d = agg.prepare(df, use_scope)
    d["month"] = d["date"].str[:7]
    return agg.aggregate(d, "month", pd.Series(totals, name="articles_total"), kappa, lam)


def test_tau_mapping():
    assert [c.tau(k) for k in range(4)] == [0, 1 / 3, 2 / 3, 1]


def test_severity_max_type_and_scope():
    assert c.severity(["tariff", "tech_export"], "economy") == 0.5
    assert c.severity(["tariff", "financial_freeze"], "sector") == pytest.approx(0.8)
    assert c.severity(["tariff"], "firm") == pytest.approx(0.15)
    assert c.severity([], "economy") == 0
    assert c.severity(["tariff"], None) == 0.3  # missing scope -> economy
    assert c.severity(["tariff"], "firm", use_scope=False) == 0.3
    assert c.fin_severity(["tariff", "financial_blocking"], "economy") == 0.8
    assert c.fin_severity(["tech_export"], "economy") == 0


def test_aggregate_basic_and_nan():
    m = agg_month([row("a", "2020-01-05", 3, "tech_export"), row("b", "2020-01-06", 0, "tariff"),
                   row("c", "2020-02-01", 0, "tariff")], {"2020-01": 100, "2020-02": 100, "2020-03": 100})
    jan = m.loc["2020-01"]
    assert jan["n_relevant"] == 2 and jan["n_threat3"] == 1 and jan["n_threat0"] == 1
    assert jan["sum_tau"] == pytest.approx(1.0) and jan["sum_tau_v"] == pytest.approx(0.5)
    assert jan["I"] == pytest.approx(0.5) and jan["F"] == pytest.approx(0.01)
    assert jan["P"] == pytest.approx(1 - math.exp(-0.01)) and jan["R"] == pytest.approx(jan["P"] * 0.5)
    assert np.isnan(m.loc["2020-02", "I"]) and np.isnan(m.loc["2020-02", "R"])  # sum tau = 0
    assert m.loc["2020-03", "n_relevant"] == 0 and np.isnan(m.loc["2020-03", "R"])  # empty month kept


def test_small_f_approximation():
    m = agg_month([row("a", "2020-01-05", 2, "financial_freeze")], {"2020-01": 1_000_000})
    j = m.loc["2020-01"]
    assert j["R"] == pytest.approx(j["sum_tau_v"] / 1_000_000, rel=1e-4)  # R ~ kappa sum(tau v)/|D|
    m2 = agg_month([row("a", "2020-01-05", 2, "financial_freeze")], {"2020-01": 1_000_000}, kappa=3)
    assert m2.loc["2020-01", "R"] == pytest.approx(3 * j["R"], rel=1e-4)


def test_scope_switch():
    rows = [row("a", "2020-01-05", 3, "tariff", scope="firm")]
    assert agg_month(rows, {"2020-01": 10}).loc["2020-01", "I"] == pytest.approx(0.15)
    assert agg_month(rows, {"2020-01": 10}, use_scope=False).loc["2020-01", "I"] == pytest.approx(0.3)


def test_lambda_third_and_recompute_from_columns():
    rows = [row("a", "2020-01-05", 3, "tech_export"),
            row("b", "2020-01-06", 3, "financial_freeze", target="third_country", lesson=True),
            row("x", "2020-01-07", 3, "financial_freeze", target="third_country", lesson=False)]  # not a lesson: excluded
    m = agg_month(rows, {"2020-01": 100}, lam=0.5).loc["2020-01"]
    assert m["n_relevant"] == 2
    assert m["sum_tau"] == pytest.approx(1.5) and m["sum_tau_v"] == pytest.approx(0.5 + 0.5 * 1.0)
    assert m["sum_tau_fin"] == pytest.approx(0.5)  # lesson counts in R^fin
    assert m["I_fin"] == pytest.approx(1.0) and m["R_fin"] > 0
    # lambda can be changed from the CSV columns
    assert m["sum_tau_direct"] + 0.2 * m["sum_tau_lesson"] == pytest.approx(1.2)
    assert agg_month(rows, {"2020-01": 100}, lam=0).loc["2020-01", "sum_tau"] == pytest.approx(1.0)


def test_counter_sanctions_and_irrelevant_excluded():
    rows = [row("a", "2020-01-05", 3, "tariff", target="none"), row("b", "2020-01-06", 3, "tariff", relevant=False),
            row("c", "2020-01-07", 2, "tariff", target="china_camp")]
    m = agg_month(rows, {"2020-01": 10}).loc["2020-01"]
    assert m["n_relevant"] == 1 and m["sum_tau"] == pytest.approx(2 / 3)


def test_fin_uses_only_financial_types():
    rows = [row("a", "2020-01-05", 3, "tech_export;financial_blocking"), row("b", "2020-01-06", 3, "tariff")]
    m = agg_month(rows, {"2020-01": 100}).loc["2020-01"]
    assert m["sum_tau_fin"] == pytest.approx(1.0) and m["I_fin"] == pytest.approx(0.8)
    assert m["sum_tau"] == pytest.approx(2.0) and m["I"] == pytest.approx((0.8 + 0.3) / 2)


def test_without_tariffs():
    rows = [row("a", "2020-01-05", 3, "tariff"), row("b", "2020-01-06", 3, "tariff;tech_export"),
            row("c", "2020-01-07", 2, "tech_export"), row("d", "2020-01-08", 3, "")]
    m = agg_month(rows, {"2020-01": 100}).loc["2020-01"]
    assert m["n_relevant"] == 4 and m["n_relevant_nt"] == 3  # only the tariff-only article drops out
    assert m["n_threat3"] == 3 and m["n_threat3_nt"] == 2
    assert m["sum_tau_nt"] == pytest.approx(1 + 2 / 3 + 1)
    assert m["sum_tau_v_nt"] == pytest.approx(0.5 + 2 / 3 * 0.5)  # b keeps tech_export only, d has no type
    assert m["I_nt"] == pytest.approx(m["sum_tau_v_nt"] / m["sum_tau_nt"])
    assert m["sum_tau_fin"] == 0  # the financial sub-index never contained tariffs


def test_tone_and_lesson_grids():
    assert c.reach_coef("neutral", "sector") == 1.0 and c.reach_coef("alarmed", "economy") == 2.0
    assert c.reach_coef(None, None) == 1.0 and c.reach_coef(float("nan"), "") == 1.0  # srus-v1 results
    assert c.reach_coef("alarmed", "economy", use_tone=False) == 1.0
    assert c.lesson_mult("explicit", "threatened") == 1.0 and c.lesson_mult("implicit", "none") == 0.2
    assert c.lesson_mult(None, None) == 1.0 and c.lesson_mult("none", "possible") == c.lesson_mult("implicit", "possible")
    # a more alarmed or wider article never gets a smaller coefficient
    for t in c.TONES:
        assert list(c.TONE_REACH_C[t].values()) == sorted(c.TONE_REACH_C[t].values())
    assert all(c.TONE_REACH_C[a][r] <= c.TONE_REACH_C[b][r] for a, b in zip(c.TONES, c.TONES[1:]) for r in c.REACHES)


def test_tone_only_enters_the_exponent_and_lessons_use_the_grid():
    base = [row("a", "2020-01-05", 3, "tech_export"), row("b", "2020-01-06", 3, "financial_freeze", target="third_country", lesson=True)]
    plain = agg_month(base, {"2020-01": 100}).loc["2020-01"]
    tone = {"tone": "alarmed", "future_reach": "economy", "china_link": "explicit", "transferability": "possible"}
    rows = [{**r, **tone} for r in base]
    m = agg_month(rows, {"2020-01": 100}).loc["2020-01"]
    assert m["I"] == pytest.approx((1.0 * 0.5 + 0.5 * 0.7 * 1.0) / (1.0 + 0.5 * 0.7))  # lesson tau = 1 x lambda 0.5 x m 0.7
    assert m["Fc"] == pytest.approx(2.0 * m["sum_tau"] / 100) and m["P"] == pytest.approx(1 - math.exp(-m["Fc"]))
    off = agg.aggregate(agg.prepare(pd.DataFrame(rows), use_tone=False).assign(month="2020-01"), "month",
                        pd.Series({"2020-01": 100}, name="articles_total")).loc["2020-01"]
    assert off["R"] == pytest.approx(plain["R"]) and off["Fc"] == pytest.approx(off["F"])


def test_window_sums_additive():
    rows = [row("a", "2020-01-05", 3, "tariff"), row("b", "2020-02-05", 2, "tech_export"), row("c", "2020-02-09", 1, "tariff")]
    m = agg_month(rows, {"2020-01": 100, "2020-02": 100})
    win = m[["sum_tau", "sum_tau_v", "articles_total"]].sum()
    d = agg.prepare(pd.DataFrame(rows))
    assert win["sum_tau"] == pytest.approx(d["tau"].sum()) and win["sum_tau_v"] == pytest.approx(d["tau_v"].sum())


# --- scorer (no LLM: chat_json is mocked)

def args(**kw):
    return argparse.Namespace(model="m", reason=True, max_tokens=200, **kw)


GOOD = {"relevant": True, "sanctioner": "us", "target": "china", "threat": 2, "types": ["tariff", "tariff", "tech_export"],
        "scope": "sector", "third_country_lesson": False, "impact_downplayed": True, "reason": "bill", "tone": "warning", "future_reach": "economy", "china_link": "explicit", "transferability": "threatened"}


def test_parse_result_ok_and_dedup():
    r = sc.parse_result(GOOD)
    assert r["types"] == ["tariff", "tech_export"] and r["threat"] == 2 and r["impact_downplayed"] is True


def test_parse_result_blanks_lesson_fields_for_non_lessons():
    assert sc.parse_result(GOOD)["china_link"] == "none" and sc.parse_result(GOOD)["transferability"] == "none"
    r = sc.parse_result({**GOOD, "third_country_lesson": True})
    assert r["china_link"] == "explicit" and r["transferability"] == "threatened"


@pytest.mark.parametrize("bad", [{"tone": "angry"}, {"future_reach": "world"}, {"china_link": "x"}, {"transferability": "x"},
                                 {"threat": 4}, {"threat": True}, {"types": ["nope"]}, {"scope": "global"}, {"target": "x"},
                                 {"relevant": "yes"}, {"types": "tariff"}])
def test_parse_result_rejects(bad):
    with pytest.raises((ValueError, KeyError, TypeError)):
        sc.parse_result({**GOOD, **bad})


def test_score_one_with_mock(monkeypatch):
    art = {"id": "1", "date": "2020-01-01", "title": "t", "excerpt": "e"}
    resp = {"usage": {"prompt_tokens": 5, "completion_tokens": 3}}
    monkeypatch.setattr(sc, "chat_json", lambda *a, **k: (GOOD, resp, None))
    r = sc.score_one(art, args())
    assert r["relevant"] is True and r["prompt"] == "srus-v2" and r["tokens_in"] == 5
    monkeypatch.setattr(sc, "chat_json", lambda *a, **k: ({**GOOD, "threat": 9}, resp, None))
    assert sc.score_one(art, args())["relevant"] is None  # failure row, retried on re-run
    monkeypatch.setattr(sc, "chat_json", lambda *a, **k: (None, None, "HTTP 500"))
    assert sc.score_one(art, args())["error"] == "HTTP 500"


def test_stage1_aliases_and_keywords():
    assert c.SANCTIONER_PATTERNS["eu"].search("欧盟对华加征关税") and c.SANCTIONER_PATTERNS["west"].search("西方国家制裁俄罗斯")
    assert c.SANCTIONER_PATTERNS["west"].search("欧美") and c.SANCTIONER_PATTERNS["west"].search("北约")
    for neg in ("中西方文化交流", "西方极乐世界", "欧洲杯"):  # not the West / EU as an actor
        assert not any(p.search(neg) for p in c.SANCTIONER_PATTERNS.values())
    for kw in ("制裁", "关税", "冻结俄罗斯外汇储备", "SWIFT", "次级制裁", "出口管制", "摘牌"):
        assert c.SANCTION_ALL.search(kw), kw
    assert not c.SANCTION_ALL.search("文化交流活动")


def test_summarise_and_resume(tmp_path):
    out, csv = tmp_path / "s.jsonl", tmp_path / "s.csv"
    ok = {"id": "1", "date": "2020-01-01", **sc.parse_result(GOOD), "reason": "r", "model": "m", "prompt": "srus-v2"}
    bad = {"id": "2", "date": "2020-01-02", "relevant": None, "model": "m", "prompt": "srus-v2", "error": "x"}
    out.write_text("\n".join(json.dumps(r) for r in (bad, ok)) + "\n")
    sc.summarise(out, csv)
    df = pd.read_csv(csv)
    assert len(df) == 1 and df.loc[0, "types"] == "tariff;tech_export"
    done = {r["id"] for r in sc.read_jsonl(out) if r.get("relevant") is not None}
    assert done == {"1"}  # the failed one is retried
    with pytest.raises(SystemExit):
        sc.check_prompt_version([{"prompt": "gpr-v2"}], out, "srus-v2")


# --- label sample

def test_stratified_sample_deterministic():
    s = pd.DataFrame({"article_id": [f"{i:04d}" for i in range(500)], "relevant": [i % 3 == 0 for i in range(500)],
                      "threat": [i % 4 for i in range(500)]})
    a, b = ls.stratified_sample(s, 100, 42), ls.stratified_sample(s, 100, 42)
    assert a["article_id"].tolist() == b["article_id"].tolist()
    assert set(a["stratum"]) == set(s.assign(k=np.where(s.relevant, "rel" + s.threat.astype(str), "irrelevant")).k)
    assert all(g.size >= 10 for _, g in a.groupby("stratum"))


def test_cohen_kappa():
    x = pd.Series([0, 1, 2, 3, 0, 1])
    assert ls.cohen_kappa(x, x) == pytest.approx(1.0)
    a, b = pd.Series([1, 1, 0, 0]), pd.Series([1, 0, 1, 0])
    assert ls.cohen_kappa(a, b) == pytest.approx(0.0)
    assert ls.cohen_kappa(pd.Series([0, 3]), pd.Series([3, 0]), "quadratic") == pytest.approx(-1.0)


def test_daily_aggregation_additive_and_empty_day():
    rows = [row("a", "2020-01-05", 3, "tech_export"), row("b", "2020-01-05", 2, "tariff"), row("c", "2020-01-07", 1, "tariff")]
    d = agg.prepare(pd.DataFrame(rows))
    totals = pd.Series({"2020-01-05": 10, "2020-01-06": 0, "2020-01-07": 20}, name="articles_total")
    daily = agg.aggregate(d, "date", totals)
    assert daily.loc["2020-01-05", "n_relevant"] == 2 and daily.loc["2020-01-06", "n_relevant"] == 0
    assert daily.loc["2020-01-06", "F"] == 0  # a day without any article: F = 0, not NaN or inf
    month = agg.aggregate(d.assign(month="2020-01"), "month", pd.Series({"2020-01": 30}, name="articles_total"))
    assert daily["sum_tau"].sum() == pytest.approx(month.loc["2020-01", "sum_tau"])  # sums are window-additive


def test_fill_days_keeps_a_gapless_series():
    import weekly_aggregates as wa
    daily = pd.DataFrame({"articles_total": [5, 7], "share_any_usa": [0.2, 0.5], "share_alias_mentions": [0.1, 0.4]},
                         index=["2020-01-01", "2020-01-03"])
    daily.index.name = "date"
    out = wa.fill_days(daily)
    assert list(out.index) == ["2020-01-01", "2020-01-02", "2020-01-03"]
    assert out.loc["2020-01-02", "articles_total"] == 0 and out.loc["2020-01-02", "share_any_usa"] == 0


def test_ai_gpr_extract_keeps_both_directions():
    raw = pd.DataFrame({"Date": ["2009-12-01", "2010-02-01", "2010-01-01"], "USA|China": [1.0, 3.0, 2.0], "China|USA": [4.0, 6.0, 5.0]})
    out = gpr.extract(raw, "2010-01")
    assert out["month"].tolist() == ["2010-01", "2010-02"]
    assert out["us_to_china"].tolist() == [2.0, 3.0] and out["china_to_us"].tolist() == [5.0, 6.0]


# --- bin-score index (step 2: the grader sees the extracted features, S = scale x sum of scores / all articles)

def test_score_bin_boundaries():
    assert [c.score_bin(x) for x in (0, 0.19, 0.2, 0.39, 0.4, 0.6, 0.79, 0.8, 1.0)] == [1, 1, 2, 2, 3, 4, 4, 5, 5]


def test_grade_prompt_contains_the_features():
    feats = {"sanctioner": "us", "target": "china", "threat": 3, "types": "financial_freeze;tech_export", "scope": "economy",
             "tone": "alarmed", "future_reach": "economy", "third_country_lesson": False}
    text = c.build_grade_messages(feats)[1]["content"]
    for part in ("threat level", ": 3", "financial_freeze, tech_export", "alarmed", "third-country lesson: no", "0.8-1.0"):
        assert part in text
    assert "- link to China" not in text  # that feature line is only for lessons
    lesson = c.build_grade_messages({**feats, "third_country_lesson": True, "china_link": "explicit", "transferability": "threatened"})[1]["content"]
    assert "link to China (implicit, explicit): explicit" in lesson and "threatened" in lesson
    assert "reason" not in c.build_grade_messages(feats, with_reason=False)[1]["content"].split("Reply as JSON")[1]
    assert "measure types: none" in c.build_grade_messages({**feats, "types": float("nan")})[1]["content"]


@pytest.mark.parametrize("bad", [{"score": 1.2}, {"score": -0.1}, {"score": "0.5"}, {"score": True}, {}, {"score": None}])
def test_parse_grade_rejects(bad):
    with pytest.raises((ValueError, KeyError, TypeError)):
        gr.parse_grade(bad)


def test_parse_grade_ok():
    assert gr.parse_grade({"score": 0.73}) == 0.73 and gr.parse_grade({"score": 1}) == 1.0 and gr.parse_grade({"score": 0}) == 0.0


def test_grade_one_with_mock(monkeypatch):
    r0 = {"article_id": "1", "date": "2020-01-01", "threat": 3, "types": "tariff"}
    monkeypatch.setattr(gr, "chat_json", lambda *a, **k: ({"score": 0.83, "reason": "freeze"}, {"usage": {}}, None))
    r = gr.grade_one(r0, args())
    assert r["score"] == 0.83 and r["bin"] == 5 and r["prompt"] == c.GRADE_PROMPT_VERSION
    monkeypatch.setattr(gr, "chat_json", lambda *a, **k: ({"score": 3}, {"usage": {}}, None))
    assert gr.grade_one(r0, args())["score"] is None
    monkeypatch.setattr(gr, "chat_json", lambda *a, **k: (None, None, "boom"))
    assert gr.grade_one(r0, args())["error"] == "boom"


def test_to_grade_keeps_what_enters_the_index():
    df = pd.DataFrame([row("a", "2020-01-05", 2), row("b", "2020-01-05", 0, target="none"), row("c", "2020-01-05", 1, target="third_country", lesson=True),
                       row("d", "2020-01-05", 1, target="third_country"), row("e", "2020-01-05", 1, relevant=False)])
    assert sorted(gr.to_grade(df)["article_id"]) == ["a", "c"]


def graded(rows, totals, grades, base=(2020, 2020)):
    d = agg.prepare(pd.DataFrame(rows), grades=pd.Series(grades))
    d["month"] = d["date"].str[:7]
    t = pd.Series(totals, name="articles_total")
    scale = agg.score_scale(agg.aggregate(d, "month", t), base)
    return agg.aggregate(d, "month", t, scale=scale), scale


def test_score_index_is_scaled_mean_of_scores():
    rows = [row("a", "2020-01-05", 3, "financial_freeze"), row("b", "2020-01-09", 2, "tariff"), row("c", "2020-02-02", 2, "tech_export")]
    m, scale = graded(rows, {"2020-01": 100, "2020-02": 200}, {"a": 0.9, "b": 0.5, "c": 0.4})
    assert m["sum_score"].tolist() == pytest.approx([1.4, 0.4])
    raw = m["sum_score"] / m["articles_total"]
    assert scale == pytest.approx(100 / raw.mean())  # the base-period mean of S is 100
    assert m["S"].mean() == pytest.approx(100) and m["S"].iloc[0] == pytest.approx(scale * 1.4 / 100)
    assert m["S_nt"].iloc[0] == pytest.approx(scale * 0.9 / 100)  # the tariff-only article scores 0
    assert m["S_fin"].tolist() == pytest.approx([scale * 0.9 / 100, 0])  # only the financial article


def test_ungraded_relevant_article_counts_zero_and_windows_add_up():
    rows = [row("a", "2020-01-05", 3, "financial_freeze"), row("b", "2020-02-05", 2, "tech_export")]
    m, scale = graded(rows, {"2020-01": 100, "2020-02": 100}, {"a": 0.8})
    assert m["sum_score"].tolist() == pytest.approx([0.8, 0.0])
    # rolling windows are ratios of window sums: two months together = (sum of sums) / (sum of articles)
    assert scale * m["sum_score"].sum() / m["articles_total"].sum() == pytest.approx(m["S"].mean())


def test_evaluate_grades(capsys):
    both = pd.DataFrame({"article_id": list("abcd"), "score_bin": ["1", "2", "3", "5"]})
    grades = pd.DataFrame({"article_id": list("abcd"), "score": [0.1, 0.3, 0.7, 0.95]})
    ls.evaluate_grades(both, grades)
    out = capsys.readouterr().out
    assert "n=4" in out and "accuracy 0.750" in out and "within one bin 1.000" in out


def test_scale_uses_the_daily_mean_like_the_ai_gpr():
    rows = [row("a", "2020-01-05", 3, "financial_freeze"), row("b", "2020-01-09", 2, "tech_export")]
    d = agg.prepare(pd.DataFrame(rows), grades=pd.Series({"a": 0.9, "b": 0.3}))
    totals = pd.Series({"2020-01-05": 10, "2020-01-09": 30, "2020-01-12": 20, "2020-01-13": 0}, name="articles_total")
    daily = agg.aggregate(d, "date", totals)
    scale = agg.score_scale(daily, (2020, 2020))
    sbar = (0.9 / 10 + 0.3 / 30 + 0 / 20) / 3  # days without an article are skipped; days with articles but no score count 0
    assert scale == pytest.approx(100 / sbar)
    assert agg.aggregate(d, "date", totals, scale=scale)["S"][totals > 0].mean() == pytest.approx(100)


def test_extensive_margin_counts_articles_above_the_threshold():
    rows = [row("a", "2020-01-05", 3, "financial_freeze"), row("b", "2020-01-05", 2, "tariff"), row("c", "2020-01-09", 2, "tech_export")]
    d = agg.prepare(pd.DataFrame(rows), grades=pd.Series({"a": 0.9, "b": 0.6, "c": 0.59}))
    assert d["high"].tolist() == [1.0, 1.0, 0.0] and d["high_nt"].tolist() == [1.0, 0.0, 0.0]  # 0.6 counts; tariff-only drops out of _nt
    totals = pd.Series({"2020-01-05": 10, "2020-01-09": 20}, name="articles_total")
    daily = agg.aggregate(d, "date", totals)
    scale_ext = agg.score_scale(daily.assign(sum_score=daily["n_score_high"]), (2020, 2020))
    out = agg.aggregate(d, "date", totals, scale=1.0, scale_ext=scale_ext)
    assert out["n_score_high"].tolist() == [2, 0] and out["S_ext"].tolist() == pytest.approx([scale_ext * 0.2, 0])
    assert out["S_ext"].mean() == pytest.approx(100)
    assert agg.prepare(pd.DataFrame(rows), grades=pd.Series({"a": 0.9, "b": 0.6, "c": 0.59}), high=0.8)["high"].tolist() == [1.0, 0.0, 0.0]
