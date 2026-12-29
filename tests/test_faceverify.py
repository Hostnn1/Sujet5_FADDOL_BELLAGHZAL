"""Tests locaux pour FaceVerify. Aucun fichier personnel écrit sur disque."""
from pathlib import Path
from unittest.mock import patch
import io
import sys
import unittest
from PIL import Image
from streamlit.testing.v1 import AppTest
import streamlit as st

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app import processing as proc, science
from src import verification as vf

LABELS={'MATCH':'Correspondance détectée','NO MATCH':'Non-correspondance',
        'INCONCLUSIVE':'Comparaison impossible'}


def bodies(app):
    return ''.join(x.proto.body for x in app.html if not x.proto.body.startswith('<style>'))


def click(a,key):
    a.button(key=key).click().run()
    if a.exception:
        raise AssertionError(a.exception[0].message)
    return a


def start():
    a=AppTest.from_file(str(ROOT/'app/main.py'),default_timeout=15).run()
    if a.exception or a.error:
        raise AssertionError(str(a.exception)+str(a.error))
    return a


def encoded(img,kind='PNG',**options):
    data=io.BytesIO()
    img.save(data,kind,**options)
    return data.getvalue()


def inputs(idx):
    # Fichiers d’importation en mémoire, distincts des JPEG mis en cache.
    return [encoded(proc.prepare(d).resize((320,320))) for d in science.demo(idx)[1]]


class FaceVerify(unittest.TestCase):
    def test_local(self):
        self.assertEqual(sys.version_info[:2], (3, 11))
        self.assertEqual(st.get_option('server.address'),'127.0.0.1')
        self.assertFalse(st.get_option('browser.gatherUsageStats'))
        self.assertTrue(st.get_option('server.enableXsrfProtection'))
        self.assertFalse(vf.dlib.DLIB_USE_CUDA)
        self.assertEqual(vf.v.digest(vf.FILE),vf.SHA)

    def test_navigation(self):
        a=start()
        for val in ['Face','98,90 %','91,00 %','0,999057','14,545 ms','LFW DevTest']:
            self.assertIn(val,bodies(a))
        click(a,'start')
        self.assertEqual(len(a.file_uploader),2)
        self.assertTrue(a.button(key='verify').disabled)
        self.assertEqual(len(a.camera_input),0)
        click(a,'nav2')
        for label in science.CHARTS:
            a.selectbox[0].select(label).run()
            self.assertFalse(a.exception or a.error)
            self.assertTrue(a.image)
        self.assertIn('900',bodies(a))
        click(a,'nav3')
        self.assertIn('0.09066983476042456',bodies(a))
        click(a,'nav0')
        self.assertIn('Vérification',bodies(a))

    def test_examples_cached_only(self):
        detector,predictor,_=vf.models()
        class Disabled:
            def compute_face_descriptor(self,*args):
                raise AssertionError('ResNet appelé pour une paire en cache')
        a=click(start(),'nav1')
        with patch.object(vf,'models',return_value=(detector,predictor,Disabled())):
            for idx in science.DEMOS:
                with self.subTest(idx=idx):
                    row,_=science.demo(idx)
                    r,traces=proc.analyze([],demo_id=idx)
                    self.assertEqual(r['decision'],row['decision'])
                    if row['distance']:
                        self.assertAlmostEqual(r['distance'],float(row['distance']),delta=1e-5)
                        for tr in traces:
                            self.assertEqual(tr['alignement'][0].num_parts,5)
                            self.assertEqual(tr['alignement'][1].shape,(150,150,3))
                            self.assertEqual(len(tr['extraction']),128)
                    else:
                        self.assertIsNone(r['distance'])
                        self.assertNotIn('distance',r['steps'])
                        self.assertEqual(r['faces'][0],2 if idx==11 else 0)
                    click(a,f'case{idx}')
                    self.assertFalse(a.button(key='verify').disabled)
                    click(a,'verify')
                    self.assertIn(LABELS[row['decision']],bodies(a))
                    self.assertTrue(a.expander)
                    self.assertFalse(a.error)
        click(a,'personal')
        self.assertIsNone(a.session_state['demo'])
        self.assertEqual(len(a.file_uploader),2)

    def test_import_replace_reset(self):
        a=click(start(),'start')
        x,y=inputs(1)
        for i,data in enumerate((x,y)):
            a.file_uploader[i].set_value((f'{i}.png',data,'image/png'))
        a.run()
        click(a,'verify')
        self.assertIn('Correspondance détectée',bodies(a))
        self.assertIn('128 composantes',bodies(a))
        a.file_uploader[1].set_value(('autre.png',inputs(501)[0],'image/png')).run()
        self.assertNotIn('class="result"',bodies(a))
        click(a,'verify')
        self.assertIn('Non-correspondance',bodies(a))
        click(a,'reset')
        self.assertTrue(a.button(key='verify').disabled)
        self.assertFalse(any(f.value for f in a.file_uploader))
        self.assertNotIn('data:image/jpeg',bodies(a))
        self.assertFalse(any(isinstance(val,(bytes,io.BytesIO)) for val in a.session_state.values()))

    def test_webcam_consent(self):
        a=click(start(),'nav1')
        a.toggle[1].set_value(True).run()
        self.assertEqual(len(a.camera_input),1)
        img=encoded(proc.prepare(inputs(1)[0]),'JPEG')
        a.camera_input[0].set_value(('webcam.jpg',img,'image/jpeg')).run()
        self.assertIn('data:image/jpeg',bodies(a))
        a.toggle[-1].set_value(False).run()
        self.assertFalse(a.camera_input)
        self.assertNotIn('data:image/jpeg',bodies(a))
        self.assertFalse(a.exception)

    def test_crop(self):
        a=click(start(),'nav1')
        x,y=inputs(1)
        doc=Image.new('RGB',(640,320),'white')
        doc.paste(proc.prepare(x))
        a.file_uploader[0].set_value(('document.png',encoded(doc),'image/png'))
        a.file_uploader[1].set_value(('selfie.png',y,'image/png'))
        a.run()
        a.toggle[1].set_value(True).run()
        a.slider[0].set_range(0,50).run()
        self.assertIn('320 × 320',bodies(a) + str([c.value for c in a.caption]))
        click(a,'verify')
        self.assertIn('Correspondance détectée',bodies(a))
        a.slider[0].set_range(1,2).run()
        self.assertTrue(a.error)
        self.assertTrue(a.button(key='verify').disabled)
        click(a,'nav0')
        click(a,'nav1')
        self.assertFalse(any(f.value for f in a.file_uploader))
        self.assertFalse(a.slider)

    def test_invalid(self):
        a=click(start(),'start')
        a.file_uploader[0].set_value(('faux.png',b'abc','image/png')).run()
        self.assertTrue(a.error)
        self.assertTrue(a.button(key='verify').disabled)
        with self.assertRaises(ValueError):
            proc.prepare(b'1'*(proc.MAX_BYTES+1))
        with self.assertRaises(ValueError):
            proc.prepare(encoded(Image.new('RGB',(8200,1))))
        with self.assertRaises(ValueError):
            proc.prepare(encoded(Image.new('RGB',(50,50)),'BMP'))

    def test_exif(self):
        exif=Image.Exif()
        exif[274]=6
        im=proc.prepare(encoded(Image.new('RGB',(240,160)),'JPEG',exif=exif))
        self.assertEqual(im.size,(160,240))
        self.assertNotIn(274,im.getexif())

    def test_live_raw_match(self):
        for i in (1,501,11,131):
            with self.subTest(idx=i):
                x,y=inputs(i)
                steps=[]
                out,_=proc.analyze([proc.prepare(x),proc.prepare(y)],steps.append)
                baseline=vf.verify(x,y)
                for k in ('decision','threshold','distance','status_a','status_b'):
                    self.assertEqual(out[k],baseline[k])
                self.assertIn('decision',steps[-1])
        blank=Image.new('RGB',(240,240))
        out,_=proc.analyze([blank,blank])
        self.assertEqual(out['decision'],'INCONCLUSIVE')
        self.assertEqual(out['faces'],[0,0])
        self.assertNotIn('alignement',out['steps'])
        self.assertIsNone(out['distance'])

    def test_scientific_integrity(self):
        for name in ['phase3/resultats.sha256','phase4/resultats.sha256']:
            for line in (ROOT/'reports'/name).read_text().splitlines():
                digest,rel=line.split('  ',1)
                self.assertEqual(vf.v.digest(ROOT/rel),digest,rel)

    def test_frozen(self):
        r=science.results()
        self.assertEqual(r['threshold'],0.09066983476042456)
        self.assertEqual(vf.decision(r['threshold'],r['threshold']),'MATCH')
        self.assertEqual(vf.v.digest(science.CACHE),science.empreinte_cache())
        with patch.object(vf,'SHA','0'*64):
            with self.assertRaises(RuntimeError):
                vf.locked()


if __name__=='__main__':
    unittest.main(verbosity=2)
