const CACHE='integralab-v20261227-integrales-3';
const PREFIX='integralab-';
const MATH_ROOT=new URL('calculadora/',self.registration.scope);
self.addEventListener('install',event=>event.waitUntil(self.skipWaiting()));
self.addEventListener('activate',event=>event.waitUntil((async()=>{
 for(const key of await caches.keys())if(key.toLowerCase().startsWith(PREFIX)&&key!==CACHE)await caches.delete(key);
 await self.clients.claim();
})()));
self.addEventListener('fetch',event=>{
 const request=event.request,url=new URL(request.url);
 if(request.method!=='GET'||url.origin!==self.location.origin)return;
 const navigation=request.mode==='navigate';
 const math=url.href.startsWith(MATH_ROOT.href)&&!url.search;
 if(!navigation&&!math)return;
 event.respondWith((async()=>{
  const cache=await caches.open(CACHE);
  if(math&&url.pathname.includes('/pyodide/')){
   const stored=await cache.match(request);if(stored)return stored;
  }
  try{
    const response=await fetch(request,{cache:navigation||math&&!url.pathname.includes('/pyodide/')?'no-store':'default'});
    if(response.ok){try{await cache.put(request,response.clone());}catch(_){}}
    return response;
  }catch(e){
    return (await cache.match(request,{ignoreSearch:navigation}))||new Response('Sin conexión. Vuelve a intentarlo cuando tengas Internet.',{status:503,headers:{'Content-Type':'text/plain; charset=utf-8'}});
  }
 })());
});
