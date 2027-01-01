"""Static oblique P3 seed-0 plates from the same rasterizer as the viewer."""
import subprocess
from PIL import Image, ImageDraw, ImageFont
from surface_maps import OUT, SHAPES, HERE


def plates():
    js = (HERE / 'surface_render.js').read_text(encoding='utf8') + """
const page=require('fs').readFileSync(process.argv[1],'utf8');
const data=JSON.parse(page.split('const data=')[1].split(';')[0]);
for(const obj of Object.values(data)){
 for(const run of obj.runs.sds0){
  const out=render(obj,run,640,520,.42,-.21,1,true);
  for(const buf of out.buffers)process.stdout.write(Buffer.from(buf))
 }
}
for(const ramp of ramps)process.stdout.write(Buffer.from(ramp.flat()))
"""
    raw = subprocess.check_output(['node','-e',js,str(OUT/'surfaces.html')])
    size = 640*520*4
    assert len(raw)==size*60+30
    offset=0
    for shape in SHAPES:
        im=Image.new('RGB',(1710,1260),'#f1f5f8')
        draw=ImageDraw.Draw(im)
        def text(x,y,s,pt=22,bold=False,anchor='mm'):
            for font in ('segoeui'+('b' if bold else ''),'DejaVuSans'+('-Bold' if bold else '')):
                try:
                    f=ImageFont.truetype(font+'.ttf',pt)
                    break
                except OSError:
                    continue
            draw.text((x,y),s,font=f,fill='#173449',anchor=anchor)
        text(34,48,shape.replace('_',' ').capitalize()+'   /   Local geometry',36,True,'lm')
        text(1674,48,'P3    •    SDS seed 0    •    Oblique view',24,False,'rm')
        text(80,120,'Handles',21,True)
        text(80,147,'per sheet',20)
        for m,(title,limit) in enumerate([('Signed relief error','12 px'),('Normal error','32°'),
                                          ('Pressure change','3'),('Height change','40 px')]):
            x=340+m*385
            text(x,102,title,24,True)
            start=60*size+15*(m==1)
            ramp=Image.frombytes('RGB',(5,1),raw[start:start+15])
            im.paste(ramp.resize((272,12),Image.Resampling.BILINEAR),(x-136,128))
            text(x-136,156,'0°' if m==1 else '−'+limit,17,False,'lm')
            text(x,156,'16°' if m==1 else '0',17)
            text(x+136,156,limit,17,False,'rm')
        for i,k in enumerate((4,8,16)):
            y=182+i*320
            text(80,y+155,str(k),42,True)
            for m in range(4):
                obj=Image.frombytes('RGBA',(640,520),raw[offset:offset+size])
                offset+=size
                tile=Image.new('RGB',obj.size,'white')
                tile.paste(obj,mask=obj.getchannel('A'))
                im.paste(tile.resize((380,309),Image.Resampling.LANCZOS),(150+m*385,y))
        text(34,1174,'Rings mark visible handles. Gray indicates missing reference support. Blue to red shows negative to positive values.',22,False,'lm')
        text(34,1215,'Relief and normals compare with the target. Pressure and height show outward changes from default inflation.',22,False,'lm')
        im.save(OUT/(shape+'.png'))


if __name__=='__main__':
    plates()
