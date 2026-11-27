import json
import html
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


class EvaluationReporter:
    def __init__(self, report_dir: str | Path):
        self.report_dir = Path(report_dir)
        self.started_at = datetime.now(timezone.utc)
        self.cases: list[dict[str, Any]] = []
        self.tests: dict[str, dict[str, Any]] = {}
        self.report_path: Path | None = None
        self.html_path: Path | None = None

    def record_test_result(
        self, test_id: str, outcome: str, duration: float | None = None
    ) -> None:
        result = self.tests.setdefault(
            test_id, {"status": "unknown", "duration_seconds": 0.0}
        )
        if outcome == "failed" or result["status"] != "failed":
            result["status"] = outcome
        if duration is not None:
            result["duration_seconds"] += duration

    def record_case(
        self,
        test_id: str,
        *,
        input: str,
        actual_output: Any,
        expected_output: Any = None,
        tool_calls: Any = None,
        expected_tools: Any = None,
        retrieval_context: Any = None,
        metrics: Iterable[Any] = (),
        checks: Iterable[dict[str, Any]] = (),
    ) -> None:
        self.cases.append(
            {
                "test_id": test_id,
                "input": input,
                "expected_output": expected_output,
                "actual_output": actual_output,
                "tool_calls": tool_calls,
                "expected_tools": expected_tools,
                "retrieval_context": retrieval_context,
                "metrics": [self._serialize_metric(metric) for metric in metrics],
                "checks": list(checks),
            }
        )

    def write(self, exit_status: int) -> Path:
        finished_at = datetime.now(timezone.utc)
        for case in self.cases:
            test_result = self.tests.get(case["test_id"], {})
            case["test_status"] = test_result.get("status", "unknown")

        statuses = [result["status"] for result in self.tests.values()]
        report = {
            "started_at": self.started_at.isoformat(),
            "finished_at": finished_at.isoformat(),
            "exit_status": exit_status,
            "summary": {
                "tests": len(self.tests),
                "passed": statuses.count("passed"),
                "failed": statuses.count("failed"),
                "skipped": statuses.count("skipped"),
                "cases": len(self.cases),
                "metrics": sum(len(case["metrics"]) for case in self.cases),
            },
            "test_results": self.tests,
            "cases": self.cases,
        }

        self.report_dir.mkdir(parents=True, exist_ok=True)
        filename = f"evaluation-{finished_at.strftime('%Y%m%dT%H%M%S%fZ')}.json"
        self.report_path = self.report_dir / filename
        self.report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=self._json_default)
            + "\n",
            encoding="utf-8",
        )
        self.html_path = self.report_path.with_suffix(".html")
        self.html_path.write_text(
            self._render_html(report),
            encoding="utf-8",
        )
        return self.report_path

    @classmethod
    def _render_html(cls, report: dict[str, Any]) -> str:
        summary = report["summary"]
        summary_cards = "".join(
            (
                f'<div class="summary-card"><span>{html.escape(label)}</span>'
                f"<strong>{summary[key]}</strong></div>"
            )
            for key, label in (
                ("tests", "Tests"),
                ("passed", "Passed"),
                ("failed", "Failed"),
                ("skipped", "Skipped"),
                ("cases", "Evaluation cases"),
                ("metrics", "Metric evaluations"),
            )
        )

        case_sections = []
        for index, case in enumerate(report["cases"], start=1):
            metric_rows = "".join(
                "<tr>"
                f"<td>{html.escape(str(metric.get('name') or 'Metric'))}</td>"
                f"<td>{html.escape(cls._display(metric.get('score')))}</td>"
                f"<td>{html.escape(cls._display(metric.get('threshold')))}</td>"
                f"<td>{html.escape(cls._display(metric.get('success')))}</td>"
                f"<td>{cls._code(metric.get('reason'))}</td>"
                "</tr>"
                for metric in case["metrics"]
            )
            metrics_html = (
                "<table><thead><tr><th>Metric</th><th>Score</th>"
                "<th>Threshold</th><th>Passed</th><th>Reason</th></tr></thead>"
                f"<tbody>{metric_rows}</tbody></table>"
                if metric_rows
                else "<p>No metric evaluations recorded.</p>"
            )
            details = []
            for label, key in (
                ("Expected output", "expected_output"),
                ("Actual output", "actual_output"),
                ("Tool calls", "tool_calls"),
                ("Expected tools", "expected_tools"),
                ("Retrieval context", "retrieval_context"),
                ("Output checks", "checks"),
            ):
                if case.get(key) is not None:
                    details.append(
                        f"<h3>{html.escape(label)}</h3>{cls._code(case[key])}"
                    )

            status = str(case.get("test_status", "unknown"))
            case_sections.append(
                '<article class="case">'
                f"<h2>Case {index}: {html.escape(status.title())}</h2>"
                f'<p class="test-id">{html.escape(case["test_id"])}</p>'
                f"<h3>Input</h3>{cls._code(case['input'])}"
                f"{''.join(details)}"
                f"<h3>Metrics</h3>{metrics_html}"
                "</article>"
            )

        started = html.escape(report["started_at"])
        finished = html.escape(report["finished_at"])
        return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Evaluation report</title>
<style>
body {{ font: 16px/1.5 system-ui, sans-serif; color: #24292f; background: #f6f8fa; margin: 0; }}
main {{ max-width: 1100px; margin: 32px auto; padding: 0 20px; }}
h1 {{ margin-bottom: 4px; }}
.meta, .test-id {{ color: #57606a; overflow-wrap: anywhere; }}
.summary {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 12px; margin: 24px 0; }}
.summary-card, .case {{ background: white; border: 1px solid #d0d7de; border-radius: 8px; padding: 16px; }}
.summary-card span, .summary-card strong {{ display: block; }}
.summary-card strong {{ font-size: 1.6rem; }}
.case {{ margin: 16px 0; }}
.case h2 {{ margin-top: 0; text-transform: capitalize; }}
pre {{ white-space: pre-wrap; overflow-wrap: anywhere; background: #f6f8fa; padding: 12px; border-radius: 6px; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ text-align: left; vertical-align: top; border: 1px solid #d0d7de; padding: 8px; }}
@media (max-width: 600px) {{ main {{ margin: 16px auto; padding: 0 12px; }} }}
</style>
</head>
<body><main>
<h1>Evaluation report</h1>
<p class="meta">Started: {started}<br>Finished: {finished}<br>Exit status: {report["exit_status"]}</p>
<section class="summary">{summary_cards}</section>
{"".join(case_sections) or "<p>No evaluation cases were recorded.</p>"}
</main></body></html>
"""

    @classmethod
    def _code(cls, value: Any) -> str:
        if isinstance(value, str):
            content = value
        else:
            content = json.dumps(
                value, indent=2, ensure_ascii=False, default=cls._json_default
            )
        return f"<pre>{html.escape(content)}</pre>"

    @staticmethod
    def _display(value: Any) -> str:
        if value is None:
            return "N/A"
        return str(value)

    @staticmethod
    def _serialize_metric(metric: Any) -> dict[str, Any]:
        return {
            "name": getattr(metric, "name", None)
            or type(metric).__name__,
            "score": getattr(metric, "score", None),
            "threshold": getattr(metric, "threshold", None),
            "success": getattr(metric, "success", None),
            "reason": getattr(metric, "reason", None),
            "evaluation_model": getattr(metric, "evaluation_model", None),
            "evaluation_cost": getattr(metric, "evaluation_cost", None),
        }

    @staticmethod
    def _json_default(value: Any) -> Any:
        if hasattr(value, "model_dump"):
            return value.model_dump(mode="json")
        if hasattr(value, "value"):
            return value.value
        return repr(value)


class TestEvaluationReporter:
    def __init__(self, reporter: EvaluationReporter, test_id: str):
        self.reporter = reporter
        self.test_id = test_id

    def record_case(self, **case: Any) -> None:
        self.reporter.record_case(self.test_id, **case)
