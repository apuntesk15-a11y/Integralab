// El ejercicio nunca se envía por red. El Worker carga únicamente archivos de este sitio.
let runtime = null, busy = false;
const modes = new Set(['auto','integral','derivada','limite','ecuacion','simplificar','factorizar','expandir','serie','taylor','matriz']);
const tell = (id,phase,text) => self.postMessage({id,type:'progress',phase,text});
async function initialize(id) {
  tell(id,'loading','Cargando Python y WebAssembly desde IntegraLab…');
  const {loadPyodide} = await import('./pyodide/pyodide.mjs');
  const py = await loadPyodide({indexURL:new URL('./pyodide/',import.meta.url).href});
  tell(id,'loading','Cargando SymPy y las reglas pedagógicas…');
  await py.loadPackage('sympy');
  const url = new URL('./motor.py',import.meta.url);
  const res = await fetch(url,{cache:'no-cache'});
  if (!res.ok) throw Error('No se encontró motor.py');
  py.runPython(await res.text());
  const solve = py.globals.get('solve_json');
  if (!solve) throw Error('No se pudo inicializar el motor');
  return {py,solve};
}
self.onmessage = async ({data:m}) => {
  if(!m || m.type!=='solve' || !Number.isSafeInteger(m.id)) return;
  if(busy) {self.postMessage({id:m.id,type:'error',kind:'busy',message:'Hay un cálculo en curso.'});return;}
  if(typeof m.problem!=='string'||m.problem.length>800||!modes.has(m.mode)){self.postMessage({id:m.id,type:'error',kind:'input',message:'Expresión u operación no admitida.'});return;}
  busy=true; let phase='load';
  try {
    if(!runtime) runtime=await initialize(m.id);
    phase='compute';
    tell(m.id,'calculating','Aplicando las reglas simbólicas y comprobando el resultado…');
    const output=JSON.parse(runtime.solve(m.problem,m.mode));
    self.postMessage({id:m.id,type:'result',output});
  } catch (e) {
    if(phase==='load') runtime=null;
    self.postMessage({id:m.id,type:'error',kind:phase,message:phase==='load'?'No se pudo cargar el entorno local. Comprueba que la carpeta calculadora esté completa y que tengas conexión en la primera carga.':'El motor simbólico no pudo completar el cálculo.'});
  } finally {busy=false;}
};
