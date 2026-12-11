import datetime as dt, tempfile, unittest
from pathlib import Path
from unittest import mock
from cloud2local import audit

D = dt.date(2026, 12, 9)
GOOD = "---\nобновлено: 2026-12-09\n---\n# A\n" + "Команда: `ssh homelab`. " * 20 + "\nСвязи [[B]]\n"


class Audit(unittest.TestCase):
    def vault(self, files):
        d = Path(tempfile.mkdtemp())
        for n, t in files.items():
            (d / n).write_text(t)
        return d

    def test_clean(self):
        v = self.vault({"A.md": GOOD, "B.md": GOOD.replace("[[B]]", "[[A]]")})
        self.assertEqual(audit.total_issues(audit.audit(v, 7, today=D)), 0)

    def test_problems(self):
        v = self.vault({"A.md": GOOD.replace("2026-12-09", "2026-11-01"), "B.md": "голый текст без даты [[Нет такой]]",
                        "Шаблон заметки.md": "---\n---\nигнорируется"})
        r = audit.audit(v, 7, today=D)
        self.assertEqual(r["notes"], 2)
        self.assertEqual(r["stale"][0][0], "A")
        self.assertEqual(r["no_date"], ["B"])
        self.assertIn("Нет такой", r["broken_links"])
        self.assertIn("B", r["no_command"])

    def test_registry(self):
        v = self.vault({"Gitea.md": GOOD})
        reg = "| Сервис | Как | Где | Порт |\n|---|---|---|---|\n| Gitea (приватный git) | Docker | stacks/gitea | 3002 |\n| Horizon Server | Docker | stacks/horizon | 25565 |\n"
        self.assertEqual(audit.audit(v, 7, reg, D)["unregistered"], ["Horizon Server"])

    def test_reliability_and_observations(self):
        from cloud2local import config, observe
        self.enterContext(mock.patch.dict(config.SETTINGS, {"notes_lang": "ru"}))
        old = GOOD.replace("2026-12-09", "2026-11-01")
        v = self.vault({"A.md": old.replace("---\n#", "надёжность: стабильная\n---\n#"), "B.md": old, "C.md": GOOD})
        r = audit.audit(v, 7, today=D)
        self.assertEqual([n for n, _ in r["stale"]], ["B"])  # A is stable and exempt from the age threshold.
        p = observe.write(v, "C", "ssh homelab uptime", "up 3 days", "аптайм расходится", today=dt.date(2026, 12, 2))
        self.assertTrue(p.name.startswith("2026-12-02-c"))
        self.assertEqual(observe.write(v, "C", "x", "y", today=dt.date(2026, 12, 2)).name, p.stem + "-2.md")
        r = audit.audit(v, 7, today=D)
        self.assertEqual(r["notes"], 3)  # Observations are listed separately.
        self.assertIn((p.stem, 7), r["observations"])
        p.write_text(p.read_text().replace("статус: ждёт", "статус: слито"))
        self.assertEqual(len(audit.audit(v, 7, today=D)["observations"]), 1)  # The second observation is still pending.


    def language(self, data=None, env=None):
        from cloud2local import config
        values, _ = config.resolve(data or {}, env or {})
        self.enterContext(mock.patch.dict(config.SETTINGS, {"notes_lang": values["notes_lang"]}))

    def test_default_english_observation_and_report(self):
        from cloud2local import observe
        self.language()
        v = self.vault({})
        p = observe.write(v, "Backups", "ls", "backup.tar", today=D)
        self.assertEqual(p.relative_to(v), Path("Observations/2026-12-09-backups.md"))
        text = p.read_text()
        for line in ("updated: 2026-12-09", "type: observation", "status: pending", 'contradicts: "[[Backups]]"',
                     "# Observation: Backups, 2026-12-09", "Command: `ls`", "Result:"):
            self.assertIn(line, text)
        report = audit.render(audit.audit(v, today=D), 7)
        self.assertTrue(report.startswith("# Notes audit: 0 notes"))
        self.assertIn("## Observations pending merge: 1", report)
        self.assertIn("- 2026-12-09-backups — 0 days", report)

    def test_russian_observation_and_report(self):
        from cloud2local import observe
        self.language({"notes": {"lang": "ru"}})
        v = self.vault({})
        p = observe.write(v, "Копии", "ls", "backup.tar", today=D)
        self.assertEqual(p.relative_to(v), Path("Наблюдения/2026-12-09-копии.md"))
        text = p.read_text()
        for line in ("обновлено: 2026-12-09", "тип: наблюдение", "статус: ждёт", 'расходится-с: "[[Копии]]"',
                     "# Наблюдение: Копии, 2026-12-09", "Команда: `ls`", "Результат:"):
            self.assertIn(line, text)
        report = audit.render(audit.audit(v, today=D), 7)
        self.assertTrue(report.startswith("# Аудит заметок: 0 шт."))
        self.assertIn("## Наблюдения ждут слияния в заметки: 1", report)
        self.assertIn("- 2026-12-09-копии — 0 дн.", report)

    def test_reads_russian_vault_under_english_defaults(self):
        self.language()
        v = self.vault({
            "Stable.md": "---\nобновлено: 2026-11-01\nнадёжность: стабильная\n---\nUse `ls`.\n",
            "Volatile.md": "---\nдата: 2026-11-01\nнадёжность: быстро меняется\n---\nUse `ls`.\n",
        })
        folder = v / "Наблюдения"
        folder.mkdir()
        (folder / "closed.md").write_text("---\nобновлено: 2026-12-01\nтип: наблюдение\nстатус: слито\n---\n")
        (folder / "open.md").write_text("---\nобновлено: 2026-12-03\nтип: наблюдение\nстатус: ждёт\n---\n")
        result = audit.audit(v, today=D)
        self.assertEqual(result["observations"], [("open", 6)])
        self.assertEqual(result["notes"], 2)
        self.assertEqual(result["no_date"], [])
        self.assertEqual(result["stale"], [("Volatile", 38)])

    def test_reads_english_vault_under_russian_output(self):
        self.language(env={"C2L_NOTES_LANG": "ru"})
        v = self.vault({
            "Stable.md": "---\nupdated: 2026-11-01\nreliability: stable\n---\nUse `ls`.\n",
            "Volatile.md": "---\ndate: 2026-11-01\nreliability: volatile\n---\nUse `ls`.\n",
        })
        for label, date in (("Observations", "2026-12-02"), ("Наблюдения", "2026-12-03")):
            folder = v / label
            folder.mkdir()
            (folder / f"{label}-open.md").write_text(f"---\nupdated: {date}\ntype: observation\nstatus: pending\n---\n")
            (folder / f"{label}-closed.md").write_text(f"---\nupdated: {date}\ntype: observation\nstatus: merged\n---\n")
        result = audit.audit(v, today=D)
        self.assertEqual(result["observations"], [("Observations-open", 7), ("Наблюдения-open", 6)])
        self.assertEqual(result["notes"], 2)
        self.assertEqual(result["no_date"], [])
        self.assertEqual(result["stale"], [("Volatile", 38)])

    def test_mixed_front_matter_is_normalized(self):
        from cloud2local.notes_vocab import front_matter
        fields, _ = front_matter('---\nобновлено: "2026-12-09"\ntype: наблюдение\nстатус: merged\n'
                                 'расходится-с: "[[Backups]]"\nreliability: быстро меняется\n---\n')
        self.assertEqual(fields, {"updated": "2026-12-09", "type": "observation", "status": "merged",
                                  "contradicts": "[[Backups]]", "reliability": "volatile"})

    def test_observe_redacts(self):
        from cloud2local import observe
        v, key = self.vault({}), "sk-abcdefghijklmnopqrstuv"
        p = observe.write(v, f"Note {key}", f"curl {key}", f"found {key}", f"the key is {key}", today=D)
        self.assertNotIn(key, p.name + p.read_text())

    def test_markdown_import_recognizes_observations_in_both_languages(self):
        from cloud2local.importers import markdown
        for lang in ("en", "ru"):
            with self.subTest(lang=lang):
                self.language({"notes": {"lang": lang}})
                v = self.vault({
                    "note.md": "# Note\n",
                    "en.md": '---\ntype: "observation"\nstatus: pending\n---\n',
                    "en-closed.md": "---\ntype: observation\nstatus: merged\n---\n",
                    "ru.md": "---\nтип: наблюдение\nстатус: ждёт\n---\n",
                    "ru-closed.md": "---\nтип: наблюдение\nстатус: слито\n---\n",
                })
                for name, status in (("Observations", "status: merged"), ("Наблюдения", "статус: слито")):
                    folder = v / name
                    folder.mkdir()
                    (folder / (name + "-open.md")).write_text("# Observation without a type field\n")
                    (folder / (name + "-closed.md")).write_text(f"---\n{status}\n---\n")
                imported = {d.title: d.tags for d in markdown.iter_documents(v) if d.text}
                self.assertEqual(imported.pop("note"), ["markdown"])
                self.assertEqual(set(imported), {"en", "ru", "Observations-open", "Наблюдения-open"})
                self.assertTrue(all(tags == ["markdown", "observation"] for tags in imported.values()))


if __name__ == "__main__":
    unittest.main()
