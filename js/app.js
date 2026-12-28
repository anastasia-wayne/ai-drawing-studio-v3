import { FilesetResolver, PoseLandmarker, FaceLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const $ = (id) => document.getElementById(id);
const canvas = $("board"), ctx = canvas.getContext("2d");
const poseModelUrl = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";
const faceModelUrl = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const lessons = [
["01 · Композиция и жест","Найди общую линию действия и баланс фигуры.","Смотри на силуэт целиком. Оцени наклон плеч, таза и опорную ногу."],
["02 · Голова и череп","Построй череп как объём, затем добавь челюсть.","Овал лица не равен черепу: оставь объём затылка и учитывай поворот."],
["03 · Оси лица","Используй найденные лицевые ориентиры для разметки.","Центральная ось и линии глаз должны повторять перспективу головы."],
["04 · Шея и плечи","Соедини основание черепа с плечевым поясом.","Проверь наклон плеч и переход от шеи к ключицам."],
["05 · Грудная клетка и таз","Раздели торс на два объёма — грудную клетку и таз.","Не рисуй корпус одним мешком: два объёма могут иметь разный наклон."],
["06 · Суставы и конечности","Построй сегменты между найденными суставами.","Сначала суставы и оси, потом цилиндрические объёмы мышц."],
["07 · Объём тела под одеждой","Восстанови скрытую анатомию по видимым ориентирам.","Это приблизительная реконструкция: ткань может скрывать суставы и контуры."],
["08 · Причёска и масса волос","Построй общую массу волос поверх формы черепа.","MediaPipe не определяет линию причёски: наметь её по референсу вручную."],
["09 · Одежда и складки","Проверь посадку одежды и направления натяжения ткани.","Складки автоматически не распознаются; ищи точки тяги на локтях, талии и сгибах."],
["10 · Светотень и финал","Заверши форму крупными световыми и теневыми массами.","Модель не вычисляет художественную светотень. Используй её каркас как основу."]
];
const poseConnections = [[0,1],[1,2],[2,3],[3,7],[0,4],[4,5],[5,6],[6,8],[9,10],[11,12],[11,13],[13,15],[15,17],[15,19],[15,21],[17,19],[12,14],[14,16],[16,18],[16,20],[16,22],[18,20],[11,23],[12,24],[23,24],[23,25],[25,27],[27,29],[29,31],[27,31],[24,26],[26,28],[28,30],[30,32],[28,32]];
let poseLandmarks=null, faceLandmarks=null, image=null, poseDetector=null, faceDetector=null, dragging=-1, points=[], basePoints=[];
let currentStage=0, opacity=0.65, showPose=true, showFace=true, showLabels=true;
const setStatus=t=>$("status").textContent=t;
function resizeCanvas(){if(!image)return;const scale=Math.min(1,1500/Math.max(image.naturalWidth,image.naturalHeight));canvas.width=Math.round(image.naturalWidth*scale);canvas.height=Math.round(image.naturalHeight*scale);render()}
function pointFromEvent(e){const r=canvas.getBoundingClientRect();return{x:(e.clientX-r.left)*canvas.width/r.width,y:(e.clientY-r.top)*canvas.height/r.height}}
function drawLine(a,b,color="#62e6d1",width=3){ctx.beginPath();ctx.moveTo(a.x*canvas.width,a.y*canvas.height);ctx.lineTo(b.x*canvas.width,b.y*canvas.height);ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke()}
function drawPoint(p,label,color="#61e6d0"){const x=p.x*canvas.width,y=p.y*canvas.height;ctx.beginPath();ctx.arc(x,y,Math.max(3,canvas.width/190),0,Math.PI*2);ctx.fillStyle=color;ctx.fill();ctx.strokeStyle="#071018";ctx.lineWidth=1.5;ctx.stroke();if(showLabels&&label){ctx.font=`${Math.max(10,canvas.width/100)}px system-ui`;ctx.fillStyle="#fff";ctx.fillText(label,x+7,y-7)}}
function render(){
 if(!image)return;ctx.clearRect(0,0,canvas.width,canvas.height);
 if($("refLayer").checked){ctx.globalAlpha=opacity;ctx.drawImage(image,0,0,canvas.width,canvas.height);ctx.globalAlpha=1}
 if(showPose&&poseLandmarks)drawPose();
 if(showFace&&faceLandmarks&&currentStage>=1)drawFace();
}
function drawPose(){
 const lm=poseLandmarks;const visible=i=>lm[i]&&((lm[i].visibility??1)>.25);
 const allowed=currentStage===0?poseConnections.filter(([a,b])=>[11,12,23,24,25,26,27,28].includes(a)||[11,12,23,24,25,26,27,28].includes(b)):poseConnections;
 allowed.forEach(([a,b])=>{if(visible(a)&&visible(b))drawLine(lm[a],lm[b],currentStage>=3?"#64e8d4":"#a99cff",Math.max(2,canvas.width/500))});
 const names={0:"нос",11:"плечо",12:"плечо",13:"локоть",14:"локоть",15:"кисть",16:"кисть",23:"таз",24:"таз",25:"колено",26:"колено",27:"стопа",28:"стопа"};
 lm.forEach((p,i)=>{if(visible(i)&&[0,11,12,13,14,15,16,23,24,25,26,27,28].includes(i))drawPoint(p,names[i]||"", "#f4c66b")});
 // Учебные эллипсы помогают увидеть крупные массы, но не являются сегментацией тела.
 if(currentStage>=3&&visible(11)&&visible(12)&&visible(23)&&visible(24)){
  const mid=(a,b)=>({x:(a.x+b.x)/2,y:(a.y+b.y)/2});
  const shoulder=mid(lm[11],lm[12]),hip=mid(lm[23],lm[24]);
  const rx=Math.abs(lm[11].x-lm[12].x)*.58, ry=Math.max(.025,Math.abs(shoulder.y-hip.y)*.32);
  ctx.save();ctx.strokeStyle="#e0a4ff";ctx.lineWidth=2;ctx.setLineDash([7,5]);
  if(currentStage>=4){ctx.beginPath();ctx.ellipse(shoulder.x*canvas.width,(shoulder.y+ry*.3)*canvas.height,Math.max(8,rx*canvas.width),Math.max(8,ry*canvas.height),0,0,Math.PI*2);ctx.stroke();ctx.beginPath();ctx.ellipse(hip.x*canvas.width,hip.y*canvas.height,Math.max(8,rx*.75*canvas.width),Math.max(8,ry*.65*canvas.height),0,0,Math.PI*2);ctx.stroke()}
  ctx.restore();
 }
}
function drawFace(){
 if(!faceLandmarks?.length)return;const lm=faceLandmarks;
 // Рисуем редкую сетку по основным контурам, чтобы не перегружать экран планшета.
 const paths=[[10,151,9,8,168,6,197,195,5,4,1,19,94,2,164,0,11,12,13,14,15,16,17,18,200,199,175,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109,10],[33,133,173,157,158,159,160,161,246,33],[362,263,466,388,387,386,385,384,398,362],[61,146,91,181,84,17,314,405,321,375,291]];
 ctx.save();ctx.strokeStyle="#62e6d1";ctx.lineWidth=Math.max(1.2,canvas.width/900);ctx.globalAlpha=.85;
 paths.forEach(path=>{ctx.beginPath();path.forEach((id,i)=>{const p=lm[id];if(!p)return;const x=p.x*canvas.width,y=p.y*canvas.height;i?ctx.lineTo(x,y):ctx.moveTo(x,y)});ctx.stroke()});
 [1,33,133,362,263,61,291,10,152].forEach((id)=>{if(lm[id])drawPoint(lm[id],"","#61e6d0")});ctx.restore();
}
async function loadModels(){
 $("analyze").disabled=true;$("engineState").textContent="Загружаю модели…";setStatus("Загружаю движок MediaPipe и модели. Нужен интернет.");
 try{
  const vision=await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
  poseDetector=await PoseLandmarker.createFromOptions(vision,{baseOptions:{modelAssetPath:poseModelUrl,delegate:"GPU"},runningMode:"IMAGE",numPoses:1});
  try{faceDetector=await FaceLandmarker.createFromOptions(vision,{baseOptions:{modelAssetPath:faceModelUrl,delegate:"GPU"},runningMode:"IMAGE",numFaces:1})}
  catch(e){console.warn("Face model unavailable; pose still works",e)}
  $("engineState").textContent=faceDetector?"MediaPipe готов":"Загружено распознавание тела";$("analyze").disabled=!image;setStatus("Модели готовы. Загрузи фото и запусти анализ.");
 }catch(err){console.error(err);$("engineState").textContent="Ошибка загрузки";setStatus("Не удалось загрузить модель. Проверь интернет и открой приложение через HTTPS-сайт, а не как локальный файл.");}
}
async function analyze(){
 if(!image)return; if(!poseDetector){await loadModels();if(!poseDetector)return}
 $("analyze").disabled=true;setStatus("Анализирую референс…");
 try{
  const pr=poseDetector.detect(image);poseLandmarks=pr.landmarks?.[0]||null;
  if(faceDetector){const fr=faceDetector.detect(image);faceLandmarks=fr.faceLandmarks?.[0]||null}
  if(!poseLandmarks&&!faceLandmarks)setStatus("Не удалось распознать человека. Попробуй фото с более видимой фигурой и лицом.");
  else setStatus(`Готово: ${poseLandmarks?"найден каркас тела":"тело не найдено"}${faceLandmarks?" и сетка лица":". Лицо не найдено"}. Перетаскивай точки для коррекции.`);
  points=poseLandmarks?poseLandmarks.map(p=>({...p})):[];basePoints=points.map(p=>({...p}));
  $("stats").innerHTML=`Точки тела: ${poseLandmarks?.length||0} / 33<br>Точки лица: ${faceLandmarks?.length||0} / 478<br>Режим: обработка одного изображения`;
  render();
 }catch(err){console.error(err);setStatus("Ошибка анализа. Попробуй другое изображение или отключи аппаратное ускорение в настройках браузера.");}
 $("analyze").disabled=false;
}
function setStage(n){currentStage=Math.max(0,Math.min(9,n));$("stage").value=String(currentStage);const l=lessons[currentStage];$("lessonTitle").textContent=l[0];$("lessonText").textContent=l[1];$("stageHint").textContent=l[2];render()}
$("file").addEventListener("change",e=>{const f=e.target.files?.[0];if(!f)return;const url=URL.createObjectURL(f);const im=new Image();im.onload=()=>{image=im;resizeCanvas();$("welcome").hidden=true;$("analyze").disabled=false;$("export").disabled=false;poseLandmarks=null;faceLandmarks=null;$("stats").textContent="Референс загружен. Нажми «Анализировать референс».";setStatus("Изображение загружено. Теперь запусти анализ.");URL.revokeObjectURL(url)};im.onerror=()=>setStatus("Не удалось открыть этот файл.");im.src=url});
$("analyze").onclick=analyze;$("stage").onchange=e=>setStage(Number(e.target.value));$("prev").onclick=()=>setStage(currentStage-1);$("next").onclick=()=>setStage(currentStage+1);
$("refLayer").onchange=render;$("poseLayer").onchange=e=>{showPose=e.target.checked;render()};$("faceLayer").onchange=e=>{showFace=e.target.checked;render()};$("labels").onchange=e=>{showLabels=e.target.checked;render()};$("opacity").oninput=e=>{opacity=Number(e.target.value)/100;render()};
$("resetPoints").onclick=()=>{if(!basePoints.length)return;points=basePoints.map(p=>({...p}));poseLandmarks=points;render();setStatus("Точки возвращены к результату автоматического анализа.")};
canvas.addEventListener("pointerdown",e=>{if(!poseLandmarks)return;const p=pointFromEvent(e),radius=Math.max(14,canvas.width/35);let best=-1,dist=radius;poseLandmarks.forEach((q,i)=>{const d=Math.hypot(q.x*canvas.width-p.x,q.y*canvas.height-p.y);if(d<dist){dist=d;best=i}});if(best>=0){dragging=best;canvas.setPointerCapture(e.pointerId)}});
canvas.addEventListener("pointermove",e=>{if(dragging<0)return;const p=pointFromEvent(e);poseLandmarks[dragging].x=Math.max(0,Math.min(1,p.x/canvas.width));poseLandmarks[dragging].y=Math.max(0,Math.min(1,p.y/canvas.height));render()});
canvas.addEventListener("pointerup",()=>{if(dragging>=0)setStatus("Точка скорректирована вручную.");dragging=-1});canvas.addEventListener("pointercancel",()=>dragging=-1);
$("export").onclick=()=>{if(!image)return;render();canvas.toBlob(blob=>{if(!blob)return;const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download="drawing-construction.png";a.click();URL.revokeObjectURL(a.href)},"image/png")};
setStage(0);
