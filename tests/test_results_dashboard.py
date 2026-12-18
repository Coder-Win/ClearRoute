import unittest,tempfile,re
from pathlib import Path
import pandas as pd
from results_dashboard.catalog import compare,compatible,metric,read,discover
from results_dashboard.build import OUT,ROOT,BOOK,PDF,titles,table,workbook,pdf,contrasts

class Results(unittest.TestCase):
    def test_directions(self):
        for k in ['mae','medae','rmse','MAPE (%)','brier','ece','queue_peak_veh','ordinary_s']:
            self.assertEqual(metric(k)[2],'Lower')
        self.assertEqual(metric('F1_score')[2],'Higher')
        self.assertEqual(metric('picp')[2],'Target')
    def test_gain(self):
        self.assertEqual(compare(8,6,'Lower'),(-2,25,'Improved'))
        self.assertEqual(compare(8,6,'Higher'),(-2,-25,'Worse'))
        self.assertEqual(compare(8,8,'Higher')[2],'Equivalent')
        for b in [0,-5]:self.assertIsNone(compare(b,1,'Lower')[1])
        self.assertIsNone(compare(3,1,'Lower',True)[1])
    def test_scope(self):
        a=dict(dataset='A',split='test',seed=42,demand=1,population='exact')
        for k in a:self.assertFalse(compatible(a,{**a,k:'other'},list(a)))
        self.assertFalse(compatible(a,{},list(a)))
    def test_unavailable(self):
        self.assertTrue(read('reports/does-not-exist.csv').empty)
    def test_inventory(self):
        self.assertEqual(set(table(19).path),{p.relative_to(ROOT).as_posix() for p in discover()})
    def test_recorded_values(self):
        for i,n in [(5,151),(11,148)]:
            self.assertEqual(len(table(i)),n)
        values=contrasts()
        pd.testing.assert_frame_equal(values,pd.read_csv(OUT/'comparisons.csv'),check_dtype=False)
        row=values.query("section==5 and proposed=='pred_q50' and metric=='medae_min'").iloc[0]
        orig=table(5).query("cohort=='Reliability exact test'").set_index('method')
        self.assertEqual(row.value,orig.loc['pred_q50','medae_min'])
        self.assertAlmostEqual(row.improvement_pct,100*(1-row.value/orig.loc['Weibull','medae_min']))
    def test_excel(self):
        from openpyxl import load_workbook
        with tempfile.TemporaryDirectory() as d:
            workbook(Path(d))
            book=load_workbook(Path(d)/BOOK,read_only=True)
            for key,i in [('Predictions',5),('Routing',11),('Inventory',19)]:
                self.assertEqual(book[key].max_row,len(table(i))+2)
            book.close()
    def test_pdf(self):
        with tempfile.TemporaryDirectory() as d:
            pdf(Path(d))
            raw=(Path(d)/PDF).read_bytes()
            self.assertTrue(raw.startswith(b'%PDF'))
            self.assertEqual(len(re.findall(rb'/Type\s*/Page\b',raw)),len(titles)+1)
    def test_views(self):
        from streamlit.testing.v1 import AppTest
        app=AppTest.from_file(str(ROOT/'app_research_results.py'),default_timeout=35).run()
        for mode in ['Presentation','Detailed research']:
            app.radio[0].set_value(mode)
            for i,title in enumerate(titles):
                with self.subTest(mode=mode,section=i):
                    app.radio[1].set_value(title).run()
                    self.assertFalse(app.exception)
                    self.assertFalse(app.warning)
                    self.assertIn(title,[v.value for v in app.title])
                    self.assertTrue(app.dataframe)
                    if mode=='Detailed research' and i in (5,11):self.assertEqual(len(app.dataframe[0].value),len(table(i)))



    def test_no_embedded_scores(self):
        import ast
        from unittest.mock import patch
        from results_dashboard import evidence
        recorded=set(table(5).medae_min.dropna())-{0,1}
        for src in (ROOT/'results_dashboard').glob('*.py'):
            source=src.read_text(encoding='utf-8-sig')
            tree=ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node,ast.Constant) and isinstance(node.value,float):
                    self.assertNotIn(node.value,recorded)
        baseline=table(5).copy()
        baseline.loc[baseline.method.eq('pred_q50'),'medae_min']=123.456
        original=evidence.table
        with patch.object(evidence,'table',side_effect=lambda i:baseline if i==5 else original(i)):
            scores=contrasts()
            self.assertEqual(scores.query("proposed=='pred_q50' and metric=='medae_min'").iloc[0].value,123.456)
    def test_navigation(self):
        from streamlit.testing.v1 import AppTest
        a=AppTest.from_file(str(ROOT/'app_research_results.py'),default_timeout=35).run()
        next(w for w in a.button if w.label.startswith('Next')).click().run()
        self.assertEqual(a.radio[1].value,titles[1])
        next(w for w in a.button if 'Previous' in w.label).click().run()
        self.assertEqual(a.radio[1].value,titles[0])


