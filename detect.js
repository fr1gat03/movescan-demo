/* MoveScan: справжнє розпізнавання меблів на фото прямо в браузері.
   Модель COCO-SSD (TensorFlow.js) знаходить предмети, ми переводимо їх у меблі з обʼємом і вагою. */
(function(){
  // клас моделі -> [назва українською, обʼєм м³, вага кг]
  var MAP={
    'couch':['Диван',2.2,80],'chair':['Стілець',0.2,6],'bed':['Ліжко',2.0,70],'dining table':['Стіл',0.6,25],
    'tv':['Телевізор',0.3,15],'refrigerator':['Холодильник',1.1,70],'microwave':['Мікрохвильова піч',0.1,12],
    'oven':['Плита',0.5,45],'potted plant':['Вазон',0.1,8],'laptop':['Ноутбук',0.02,2],'suitcase':['Валіза',0.15,12],
    'bicycle':['Велосипед',0.6,14],'clock':['Годинник',0.02,1],'vase':['Ваза',0.03,2],'sink':['Мийка',0.2,10],
    'book':['Книги',0.05,5],'keyboard':['Клавіатура',0.01,1],'teddy bear':['Мʼяка іграшка',0.05,1],'toilet':null,
    'backpack':['Рюкзак',0.05,3],'handbag':['Сумка',0.03,2],'bench':['Лавка',0.4,20],'motorcycle':null
  };
  var model=null,loading=null;
  function script(src){return new Promise(function(ok,bad){var s=document.createElement('script');s.src=src;s.onload=ok;s.onerror=function(){bad(new Error('Не вдалося завантажити '+src))};document.head.appendChild(s)})}
  async function load(say){
    if(model)return model;
    if(!loading)loading=(async function(){
      say('Завантажую модель компʼютерного зору (один раз, ~20 МБ)...');
      if(!window.tf)await script('vendor/tf.min.js');
      if(!window.cocoSsd)await script('vendor/coco-ssd.min.js');
      var url=new URL('model/model.json',document.baseURI).href;
      model=await cocoSsd.load({base:'lite_mobilenet_v2',modelUrl:url});
      return model;
    })();
    return loading;
  }
  window.MSDetect={
    run:async function(canvas,say){
      var m=await load(say);
      say('Шукаю меблі на фото...');
      var raw=await m.detect(canvas,30,0.4);
      var out=[];
      raw.forEach(function(d){var x=MAP[d.class];if(!x)return;out.push({n:x[0],v:x[1],kg:x[2],score:d.score,bbox:d.bbox,cls:d.class})});
      return out;
    }
  };
  /* Розумний режим: фото надсилається в Gemini (Google). Ключ користувач вставляє сам, він зберігається лише в його браузері. */
  var PROMPT='Ти модуль розпізнавання сервісу MoveScan, який рахує кошторис квартирного переїзду. '+
   'Знайди на фото всі речі, які перевозять під час переїзду: меблі, техніку, коробки, сумки, вазони, електроніку, килими. '+
   'Не включай вбудоване: стіни, вікна, двері, батареї, вбудовані кухонні шафи, мийки, унітази. '+
   'Однакові дрібні речі обʼєднуй (наприклад, 4 стільці). Поверни лише JSON-масив обʼєктів: '+
   '{"name": назва українською, коротко, "count": кількість, "volume_m3": орієнтовний загальний обʼєм у кубометрах з урахуванням кількості, '+
   '"weight_kg": орієнтовна загальна вага, "confidence": від 0 до 1, "box_2d": [ymin, xmin, ymax, xmax] у координатах 0-1000}.';
  async function gemini(canvas,key,say){
    say('Надсилаю фото в Gemini...');
    var b64=canvas.toDataURL('image/jpeg',0.85).split(',')[1];
    var body={contents:[{parts:[{inline_data:{mime_type:'image/jpeg',data:b64}},{text:PROMPT}]}],generationConfig:{responseMimeType:'application/json',temperature:0.2}};
    var models=['gemini-flash-lite-latest','gemini-flash-latest','gemini-3.5-flash-lite'],last='';
    for(var i=0;i<models.length;i++){
      var r=await fetch('https://generativelanguage.googleapis.com/v1beta/models/'+models[i]+':generateContent',{method:'POST',headers:{'Content-Type':'application/json','x-goog-api-key':key},body:JSON.stringify(body)});
      if(r.status===404){last='модель '+models[i]+' недоступна';continue}
      var j=await r.json();
      if(!r.ok)throw new Error((j.error&&j.error.message)||('HTTP '+r.status));
      var t=j.candidates&&j.candidates[0]&&j.candidates[0].content.parts.map(function(p){return p.text||''}).join('');
      var arr=JSON.parse(String(t).replace(/^```(json)?|```$/g,'').trim());
      if(!Array.isArray(arr))arr=arr.items||[];
      say('Gemini ('+models[i]+') відповіла');
      return arr.map(function(o){var b=o.box_2d||[0,0,0,0],W=canvas.width,H=canvas.height;var c=+o.count||1;
        return {n:String(o.name||'Предмет')+(c>1?' ('+c+' шт.)':''),v:Math.max(0.01,Math.round((+o.volume_m3||0.1)*100)/100),kg:Math.max(1,Math.round(+o.weight_kg||5)),
          score:Math.min(1,Math.max(0,+o.confidence||0.8)),bbox:[b[1]/1000*W,b[0]/1000*H,(b[3]-b[1])/1000*W,(b[2]-b[0])/1000*H]}});
    }
    throw new Error(last||'Gemini недоступна');
  }
  window.MSDetect.gemini=gemini;
})();
