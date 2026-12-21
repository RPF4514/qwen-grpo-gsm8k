import unittest
from src.score import score
class Cases(unittest.TestCase):
    pass
cases=[
 ('#### 12','12',1,1),('#### 13','12',0,1),('#### 12.0','12',1,1),
 ('The answer is 12.','12',1,0),('12','12',1,0),('12.5','12',0,0),
 ('#### -3','-3',1,1),('#### 0','0',1,1),('#### 1,234','1234',1,1),
 ('#### 12,34','1234',0,0),('12 + 0 = 12','12',0,0),('','0',0,0),
 ('#### 13\n#### 12','12',0,0),('#### 12\n#### 12','12',1,0),
 ('Answer: 13\n#### 12','12',0,1),('#### 12\nextra','12',0,0),
 (r'\boxed{12}','12',1,0),('Final answer: $12.00','12',1,0),
 ('NaN','12',0,0),('inf','12',0,0),('#### +12','12',1,1),
 ('x=12\n#### 12\n','12',1,1),('#### $12','12',1,0),
 ('#### 12.3.4','12',0,0),('#### 12','12',0,0,True),
 ('#### 120','12',0,1),('#### 1e2','100',0,0)]
for i,(s,g,c,f,*t) in enumerate(cases):
    setattr(Cases,'test_case_%02d'%i,
            lambda self,s=s,g=g,c=c,f=f,t=t:self.assertEqual(score(s,g,*t),(c,f)))

class Regression(unittest.TestCase):
    def test_therefore(self):
        self.assertEqual(score("The answer is therefore 3.\n#### 3","3"),(1,1))
    def test_branches(self):
        from src.score import reward
        for text,a,b in [('#### 12',1,1.1),('#### 13',0,0.1),('12',1,1),('13',0,0)]:
            self.assertEqual(reward(text,'12'),a)
            self.assertEqual(reward(text,'12',0.1),b)
