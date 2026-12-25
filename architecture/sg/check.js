'use strict';
const fs=require('fs');
const h=fs.readFileSync('section.html','utf8');
const probe=(new Function('document',h.split('<script>')[1].split('</script>')[0]));
class Mock {
    constructor(id){this.id=id;this.selectedIndex=0;this.value=id==='sg-case'?'scm':id==='sg-d'?'-1':'1';this.children=[];}
    getContext(){return {fillText(){},fillRect(){},strokeRect(){}}}
    append(...els){this.children.push(...els)}
    replaceChildren(){this.children=[]}
    getBoundingClientRect(){return {left:0,top:0,width:760,height:760}}
}
const elems={};const get=id=>elems[id]||(elems[id]=new Mock(id));
probe({getElementById:get,createElement:()=>new Mock(),createTextNode:v=>v});
let runs=0;
for(const k of ['scm','controlled','Exathlon','GECCO']){
 get('sg-case').value=k; get('sg-case').onchange();
 get('sg-grid').children[0].children[0].onclick({clientX:400,clientY:61});
 for (let d=-1;d<=2;d++)for(let l=0;l<8;l++)for(let h=0;h<8;h++)for(let t=0;t<2;t++){
    get('sg-d').value=''+d;get('sg-l').selectedIndex=l;get('sg-h').selectedIndex=h;get('sg-k').selectedIndex=t;
    get('sg-d').onchange();
    if(get('sg-grid').children.length!==4 || /NaN|undefined/.test(get('sg-read').textContent+get('sg-sdesc').textContent+get('sg-spark').innerHTML))throw new Error('invalid');
    runs++;
 }
 console.log(k,get('sg-read').textContent);
}
console.log('Simplified DOM check passed',runs);
