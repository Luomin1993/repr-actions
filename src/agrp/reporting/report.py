"""Generate figures, tables and a candid report from saved results only."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from .statistics import confidence_interval, paired_difference
from .figures import schematics, illustrative_figure, comparison_figures, sensitivity_figures, training_progress_figure
from ..recording import write_json

METRICS = ("success_rate", "mean_success_steps", "mean_capped_steps", "decision_time_ms",
           "search_nodes_per_decision", "latent_variance", "rollout_l1_h1", "rollout_l1_h7")


def read_experiment(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != "agrp_experiment_v1":
        raise ValueError("Not an AGRP experiment manifest")
    final_rows, curve_frames = [], []
    for entry in manifest["runs"]:
        directory = root / entry["path"]
        curve = pd.read_csv(directory / "evaluation_curve.csv")
        horizon = entry["horizon"]
        selected = curve[curve.horizon == horizon].copy() if horizon is not None else curve[curve.horizon.isna()].copy()
        if selected.empty:
            raise ValueError(f"No matching evaluations for {entry}")
        for key, value in entry.items():
            selected[key] = value
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        final = selected.sort_values("training_steps").iloc[-1].to_dict()
        # Per-run training metadata does not replace evaluation metric columns.
        final.update(summary)
        final.update(entry)
        final_rows.append(final)
        curve_frames.append(selected)
    if not final_rows:
        raise ValueError("Experiment has no completed runs")
    return manifest, pd.DataFrame(final_rows), pd.concat(curve_frames, ignore_index=True)


def markdown_table(frame, columns=None):
    if columns:
        frame = frame.loc[:, [c for c in columns if c in frame]]
    def cell(value):
        if pd.isna(value):
            return "—"
        if isinstance(value, float):
            return f"{value:.5g}"
        return str(value).replace("|", "\\|")
    lines = ["| " + " | ".join(frame.columns) + " |", "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
    lines.extend("| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None))
    return "\n".join(lines)


def generate_report(root):
    root = Path(root).resolve()
    manifest, final, curves = read_experiment(root)
    folder, figures = root / "reports", root / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    final.to_csv(folder / "per_seed_results.csv", index=False, encoding="utf-8-sig")
    curves.to_csv(folder / "evaluation_curves.csv", index=False, encoding="utf-8-sig")
    statistics = []
    for (stage, label), group in final.groupby(["stage", "label"], sort=False):
        for metric in METRICS:
            if metric in group:
                statistics.append({"stage": stage, "label": label, "metric": metric,
                                   **confidence_interval(group[metric])})
    stats = pd.DataFrame(statistics)
    stats.to_csv(folder / "seed_statistics.csv", index=False, encoding="utf-8-sig")
    write_json(folder / "seed_statistics.json", json.loads(stats.to_json(orient="records")))
    comparison = final[final.stage == "comparison"]
    paired = []
    if "agrp" in set(comparison.label):
        left = comparison[comparison.label == "agrp"].set_index("training_seed")
        for method, group in comparison[comparison.label != "agrp"].groupby("label"):
            right = group.set_index("training_seed")
            for metric in ("success_rate", "mean_capped_steps", "mean_success_steps"):
                paired.append({"contrast": f"agrp - {method}", "metric": metric,
                               **paired_difference(left[metric].to_dict(), right[metric].to_dict())})
    write_json(folder / "paired_differences.json", paired)
    if paired:
        pd.DataFrame(paired).to_csv(folder / "paired_differences.csv", index=False, encoding="utf-8-sig")
    mechanisms = pd.DataFrame([
        {"Method": "Q-Learning", "Mechanism": "Sparse observation-action table", "Limit": "Unseen observations and partial observability", "Planning": "None"},
        {"Method": "DQN", "Mechanism": "MLP action values, replay, target network", "Limit": "Approximation and training coverage", "Planning": "None"},
        {"Method": "MCPG", "Mechanism": "On-policy REINFORCE with normalized returns", "Limit": "Monte-Carlo variance; capped episode objective", "Planning": "None"},
        {"Method": "AGRP", "Mechanism": "Encoded states, learned action matrices, reward model", "Limit": "Model error, representation collapse, exponential search", "Planning": "Exhaustive learned latent rollout"},
    ])
    mechanisms.to_csv(folder / "table_1.csv", index=False, encoding="utf-8-sig")
    (folder / "table_1.md").write_text(markdown_table(mechanisms) + "\n", encoding="utf-8")
    table2 = (comparison if not comparison.empty else final).loc[:,
        ["label", "training_seed", "parameter_count", "trainable_parameter_count", "step_limit",
         "training_episodes", "training_steps", "evaluation_episodes", "updates", "training_seconds"]]
    table2.to_csv(folder / "table_2.csv", index=False, encoding="utf-8-sig")
    (folder / "table_2.md").write_text(markdown_table(table2) + "\n", encoding="utf-8")
    schematics(figures)
    illustrative_figure(figures)
    comparison_figures(root, manifest["runs"], final, figures)
    continued = manifest.get("comparison_protocol") == "continued_agrp_frozen_controls"
    baseline_continued = manifest.get("comparison_protocol") == "continued_baselines_shared_evaluation"
    if continued:
        training_progress_figure(root, manifest["runs"], figures)
    elif not baseline_continued:
        sensitivity_figures(root, manifest["runs"], curves, figures)
    profile = manifest["profile"]
    scope = ("本次为短程功能验证，不能据此确认论文的性能优势、最优维度或最优规划深度。"
             if profile in ("smoke", "development") else
             "本次按正式预算运行；结论仍需结合跨训练种子的不确定性、成功率及对照条件。")
    if continued:
        scope = "AGRP 从原检查点继续训练，其他方法沿用原模型和评估结果。各方法累计训练步数见 Table 2；本次测试场景与原比较相同。"
    if baseline_continued:
        protocol = manifest["protocol"]
        q_target = protocol.get("target_training_steps_by_method", {}).get("q_learning")
        q_scope = (f"Q-Learning 续训到累计 {q_target:,} 步，AGRP 保持现有模型。" if q_target is not None
                   else "AGRP、Q-Learning 保持现有模型。")
        scope = (f"DQN、MCPG 从现有检查点续训到累计 {protocol['target_training_steps']:,} 步；"
                 + q_scope + "四种方法全部重新评估，每个训练种子使用相同的 "
                 f"{protocol['evaluation_episodes_per_seed']} 个已保存测试任务。各方法累计训练预算仍不相同，见 Table 2。")
    lines = ["# AGRP 独立复现运行报告", "", f"实验配置：`{profile}`；流程：`{manifest['mode']}`。", "", scope, "",
             f"本报告使用的训练/参考运行：{final.path.nunique()}；训练种子：{sorted(final.training_seed.unique().tolist())}。",
             "", "## 实验边界", "",
             "这是基于明确重建环境的独立实现。原论文的具体数值未作为拟合目标；没有将原论文图片或曲线作为新实验数据。",
             "本次不强制 AGRP 胜过其他方法，也不预设 N=3 最好。", "",
             "预采集计入环境交互预算。默认不提供贪心示范；MCPG 训练按当前策略采样。评估关闭学习与 epsilon 探索，不写经验池。",
             "同一 seed 的规划深度扫描使用相同模型检查点；在线训练深度扫描使用独立标签。", "",
             "## 四方法结果", ""]
    if comparison.empty:
        lines.append("此运行没有四方法比较阶段。")
    else:
        overview = comparison.groupby("label", sort=False)[["success_rate", "mean_success_steps", "mean_capped_steps", "decision_time_ms"]].mean().reset_index()
        lines.append(markdown_table(overview))
        overview.to_csv(folder / "comparison_summary.csv", index=False, encoding="utf-8-sig")
        agrp = comparison[comparison.label == "agrp"]
        if not agrp.empty and (agrp.success_rate == 0).all():
            lines.extend(["", "**AGRP 在本次评估任务中没有成功到达目标，平均成功步数记为缺失值。该结果没有复现出性能优势。**"])
    if profile == "historical":
        lines.extend(["", "**Historical 配置的训练任务数和步数上限不一致，不能将其描述为公平预算比较。**"])
    if baseline_continued:
        lines.extend(["", "本轮保留网络结构、奖励、学习率、折扣、批量大小、目标网络同步间隔和评估策略。DQN 继承在线网络、目标网络与优化器；MCPG 继承策略网络与优化器。更新计数继续累计。",
                      "旧检查点没有经验池和未结束任务，因此重新采集经验并开启新的训练任务流。已完成的随机预采集不重复；探索率沿用原衰减进度，已到末值时保持末值。MCPG 训练使用策略采样，测试仍取最大概率动作。",
                      "只评估预算结束时的模型，不根据测试成绩选取检查点。原实验文件经过 SHA-256 核对；本轮四方法的场景列表与逐任务记录数量均已核验，见 verification.json。",
                      "平均截断步数包含全部任务：成功任务计实际用时，失败任务计环境步数上限；成功率按全部测试任务计算。下面的逐种子结果便于查看训练随机性的影响。", "",
                      markdown_table(comparison, ["label", "training_seed", "training_steps", "evaluation_episodes",
                                                  "success_rate", "mean_capped_steps", "updates"])])
        if q_target is not None:
            lines.extend(["", "Q-Learning 继承原 Q 表、随机数状态与累计更新计数，使用原表格更新规则继续学习；没有重新初始化 Q 表。"])
        source = Path(manifest["source_experiment"])
        # Only compare rounds directly when their saved scenario lists match exactly.
        if ((source / "scenarios.json").exists() and
                json.loads((source / "scenarios.json").read_text(encoding="utf-8")) ==
                json.loads((root / "scenarios.json").read_text(encoding="utf-8"))):
            _, prior, _ = read_experiment(source)
            columns = ["label", "training_seed", "training_steps", "evaluation_episodes", "success_rate", "mean_capped_steps"]
            paired_rounds = prior[prior.stage == "comparison"][columns].merge(
                comparison[columns], on=["label", "training_seed"], suffixes=("_previous", "_current"),
                validate="one_to_one")
            if not paired_rounds.empty:
                paired_rounds["success_rate_change"] = paired_rounds.success_rate_current - paired_rounds.success_rate_previous
                paired_rounds["capped_steps_change"] = paired_rounds.mean_capped_steps_current - paired_rounds.mean_capped_steps_previous
                paired_rounds.to_csv(folder / "previous_round_per_seed.csv", index=False, encoding="utf-8-sig")
                change = paired_rounds.drop(columns="training_seed").groupby("label", sort=False).mean(numeric_only=True).reset_index()
                change.to_csv(folder / "previous_round_comparison.csv", index=False, encoding="utf-8-sig")
                lines.extend(["", "## 与上一轮同任务比较", "",
                              "两轮测试列表完全相同，按训练种子配对后取均值。成功率变化为比例之差，截断步数变化为当前减去上一轮；负的步数变化表示改善。", "",
                              markdown_table(change, ["label", "training_steps_previous", "training_steps_current",
                                                       "success_rate_previous", "success_rate_current", "success_rate_change",
                                                       "mean_capped_steps_previous", "mean_capped_steps_current", "capped_steps_change"])])
    if continued:
        lines.extend(["", "AGRP 保持原方法名称、网络结构、损失函数和规划深度，继承模型权重与优化器。原检查点没有保存经验池，因此本轮重新采集训练经验并扩大缓存容量。",
                      "本报告使用预算结束时的模型；不会根据测试结果选择中途最好的一次。对照方法的原文件经 SHA-256 核对，未重新训练或改动。",
                      "训练曲线中的模型预测误差取自各检查点自身策略产生的轨迹，样本分布随策略变化，不等同于固定转移验证集上的误差比较。"])
        training_data = []
        for entry in manifest["runs"]:
            if entry["method"] != "agrp":
                continue
            directory = root / entry["path"]
            path = directory / "experience.npz"
            if not path.exists():
                continue
            with np.load(path, allow_pickle=False) as experience:
                counts = np.bincount(experience["action"], minlength=4)
                coverage = {"training_seed": entry["training_seed"], "stored_transitions": int(experience["size"]),
                            "distinct_observations": len(np.unique(experience["observation"], axis=0)),
                            "goal_transitions": int(experience["terminated"].sum()),
                            "stop": int(counts[0]), "left": int(counts[1]), "right": int(counts[2]), "straight": int(counts[3])}
            episodes = pd.read_csv(directory / "training_episodes.csv")
            coverage["session_completed_episodes"] = int((~episodes.budget_cut).sum())
            training_data.append(coverage)
        if training_data:
            write_json(folder / "training_data_coverage.json", training_data)
            lines.extend(["", "## 本轮训练数据", "", markdown_table(pd.DataFrame(training_data)), "",
                          "distinct_observations 为经验池中不同 12 维观测的数量，goal_transitions 为真实到达目标的训练转移数量。它们不包含评估任务。"])
        verification = root / "verification/comparison.csv"
        if verification.exists():
            holdout = pd.read_csv(verification)
            lines.extend(["", "## 新任务复测", "",
                          "使用另一套固定测试场景，分别评估原 AGRP 和当前 AGRP 检查点；这些场景不参与训练或中途检查点选择。其他对照方法保持原样。", "",
                          markdown_table(holdout, ["training_seed", "training_steps", "episodes", "success_rate",
                                                   "mean_success_steps", "mean_capped_steps"]), ""])
    lines.extend(["", "## 统计口径", "",
                  "均值、标准差和 95% Student-t 区间以独立训练种子为单位；不把同一模型的多个评估任务当作独立训练重复。",
                  "只有一个有效种子时不生成标准差/置信区间；某个种子无成功任务时，其成功步数不参与该指标的均值，并保留有效种子数 n。",
                  "两种方法差值按 training_seed 配对；负的 capped-steps 差值有利于 AGRP，正的 success-rate 差值有利于 AGRP。",
                  "很少的种子会产生宽区间，本报告不通过选择显著结果或筛选成功任务来宣称优势。", "",
                  "## 假设检查", "",
                  "- H1：单步/多步 L1 预测误差与潜在方差一起报告。低误差伴随近常量编码不能证明模型学到了有效动力学。",
                  "- H2：是否支持导航，以实际成功率与失败截断步数判断；不以训练损失下降代替闭环导航表现。",
                  "- H3：四方法结果及配对差值见原始统计；样本量和实际训练预算需要一起考虑。",
                  "- H4：本轮固定 N=3，未重跑维度扫描。" if continued or baseline_continued else "- H4：N 扫描见 Figure 4 和 sensitivity_success_rates，不预设三维最佳。",
                  "- H5：本轮固定 k=3，未重跑深度扫描。" if continued or baseline_continued else "- H5：同一模型 k 扫描隔离规划深度的作用；更深搜索的误差与指数计算成本须同时考虑。", ""])
    if "latent_variance" in final:
        latent = final[(final.method == "agrp") & final.latent_variance.notna()]
        if not latent.empty:
            low = latent[latent.latent_variance < 1e-4]
            lines.append(f"AGRP 评估记录中的潜在方差范围：{latent.latent_variance.min():.4g}–{latent.latent_variance.max():.4g}。低于 1e-4 的阶段/种子记录有 {len(low)} 条（可能复用相同检查点）；这是诊断提示，不是坍缩的充分判定。")
    lines.extend(["", "## 图表与可追溯数据", "",
                  "- Figure 1：问题与模型结构示意图。",
                  "- Figure 2：明确挑选的解释案例，信号种子 20；两条道路的直线路径耗时 9 步，四条道路的绕行路径耗时 5 步。不是总体性能证据。",
                  "- Figure 3：环境截图与全部测试任务步数分布；仅绘图时将超过 140 步的值显示为 140，保留原成功数/总评估数。原始数据与表格仍采用环境步数上限；另提供成功率和平均截断步数图。",
                  ("- agrp_training：按累计训练交互步数展示 AGRP 的成功率、截断步数、潜在方差和奖励预测误差。" if continued else
                   "- 本轮仅进行四方法比较，不生成维度/深度扫描图。" if baseline_continued else
                   "- Figure 4：维度损失与敏感性曲线；缺少成功任务时保留缺失，不画成零。"),
                  "- Table 1：机制与局限；Table 2：实际参数量、预算、完成任务数和训练时间。", "",
                  "所有图输出 PNG/PDF/SVG。统计、原始曲线、逐任务结果和配对差值位于 reports/；每个训练目录保留配置、检查点、损失、评估轨迹和模型诊断。",
                  "规划内存字段是追踪的同时存活张量负载估计，不包含 Python、PyTorch 分配器或整个进程内存。决策时间包含动作选择和必要的设备同步。", "",
                  "## 已知重建差异", "",
                  "奖励权重、网络结构和优化参数是明确重建值。MCPG 采用 REINFORCE 而非原文含混的 Monte-Carlo tree。",
                  "AGRP 原始模式的奖励网络只读取预测到达状态，动作相关惩罚可能存在混叠；action_conditioned 模式是独立扩展。",
                  "默认损失不强制表示非坍缩；variance_weight>0 是单独标记的稳定化扩展。动作矩阵不保证可逆或满足群关系，因此不能单凭实现称其为严格群表示。", ""])
    (folder / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return folder / "report.md"
