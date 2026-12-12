"""Self-contained report. Reads only accepted medians."""

import csv, json, pathlib, sys

root = pathlib.Path(sys.argv[1])
folder = root / "summary"


def rows(name):
    with (folder / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


win = [
    (
        r["run"],
        r["prep"],
        int(r["m"]),
        int(r["n"]),
        int(r["k"]),
        round(float(r["k96_speedup"]), 4),
        round(float(r["k64_us"]), 3),
        round(float(r["k96_us"]), 3),
    )
    for r in rows("crossover")
    if not r["run"].endswith("edge")
    and r["group"] == "2"
    and r["tile_n"] == "256"
    and r["mult"] == "1"
    and r["cap"] == "0"
]
roof = [r for r in rows("roofline") if r["tier"] == "stream" and int(r["repeats"])]
fit = [r for r in rows("roof_fit") if r["tier"] == "stream"]
expert = rows("expert")
html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>B300 流式算子对照</title>
<style>
body{margin:0;background:#f2f4f8;color:#172d42;font:15px/1.55 system-ui,sans-serif}main{max-width:1120px;margin:36px auto;padding:0 18px}section{padding:22px 24px;border-radius:16px;background:white;margin-top:18px;box-shadow:0 4px 15px #00142a08}h1,h2,h3{line-height:1.3;margin:0 0 10px}h1{font-size:32px}h2{font-size:21px}p{margin:7px 0 12px;color:#465b70}small{color:#576e88;letter-spacing:.08em}select{border:1px solid #97a8bb;border-radius:6px;background:white;font:inherit;color:inherit;padding:4px 7px;margin:0 8px 10px 4px}label{white-space:nowrap}a{color:#17659a}.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}.tile{padding:14px;border-radius:8px;background:#f4f7fc}table{border-spacing:4px;width:100%;font-variant-numeric:tabular-nums}td,th{text-align:center;padding:5px 2px;border-radius:4px;font-weight:500;font-size:13px}td{height:32px}th{font-size:12px;color:#486278}svg{display:block;width:100%;font-family:inherit}svg text{fill:#3e5269;font-size:12px}.legend{display:flex;gap:15px;flex-wrap:wrap;margin:6px 0 14px}.dot{display:inline-block;width:11px;height:11px;margin-right:5px;border-radius:30%}#info{padding:8px;background:#edf3fc;border-radius:5px;margin-top:12px} @media(max-width:800px){.pair{grid-template-columns:1fr}section{padding:14px}h1{font-size:26px}td,th{font-size:11px}}
</style><main>
<small>BLACKWELL ULTRA　/　GPU 4 · GPU 5　/　2026-12-12 UTC</small><h1>流式算子与指令吞吐</h1>
<p>数据来自两张 B300 的真机记录。点击或悬停可看原始条件。<a href="README.md">测量方法</a>　<a href="summary/">全部汇总</a></p>
<section><h2>同一组输入，K96 与 K64 谁更快？</h2>
<p>CuTe DSL 全输出 GEMM，2 CTA，256 × 256，默认缓冲，集群 2 × 1。比值 = K64 耗时 / K96 耗时。每格取各 15 轮中位数。</p>
<label>GPU<select id="gpu"><option>4</option><option>5</option></select></label>
<label>K<select id="kk"><option>768</option><option>1536</option><option>3072</option><option>6144</option><option selected>12288</option></select></label>
<label>准备<select id="mode"><option value="evicted">逐出后单发</option><option value="repeat">重复使用输入</option></select></label>
<div class="legend"><span><i class="dot" style="background:#dd9470"></i>K64 快</span><span><i class="dot" style="background:#70bda8"></i>K96 快</span><span>白色接近持平，空位为未测</span></div>
<div class="pair"><div id="nv" class="tile"></div><div id="mx" class="tile"></div></div>
<div id="info">选择有数据的单元格查看时间。小于数个百分点的差异需结合样本波动判断。</div>
</section><section><h2>流式输入下的 Roofline</h2>
<p>GPU 4，手写 TMA 环形缓冲。每 CTA 每级 32 KiB，图中点为 15 对长短调用的差分速率中位数，横轴按对数排列。各曲线单独拟合。<a href="summary/roof_fit.csv">拟合系数与残差</a></p>
<div class="legend" id="legend"></div><div class="pair"><div id="bf16"></div><div id="nvfp4"></div></div>
</section><section><h2>单个真实 NVFP4 专家的缩放成本</h2>
<p>GPU 5，FlashInfer 前向与同权重预解码 BF16 对照。标准正态合成输入。静态缩放下约 29% 的输入超过可表示范围，耗时需与误差一起看。</p>
<div class="pair" id="ffn"></div><p><a href="summary/expert.csv">专家逐点</a>　<a href="summary/panel_handoff.csv">首面板移交</a>　<a href="summary/dual.csv">K384 双描述符</a>　<a href="summary/fa4.csv">FA4</a>　<a href="s1_reference.csv">片上峰值对照</a></p></section></main>
<script>
const data=DATA,el=id=>document.getElementById(id),col=['#b66a35','#266abc','#14846e','#805aab']
function heat(){
for(const id of ['nv','mx']){
const run=(id=='nv'?(el('gpu').value==4?'nv16':'nv16_gpu5'):(el('gpu').value==4?'mx_gpu4':'mx'))
const pts=data.win.filter(r=>r[0]==run&&r[1]==el('mode').value&&r[4]==el('kk').value)
const dims=[512,2048,4096,8192,16384];let t='<h3>'+(id=='nv'?'NVFP4 · E4M3 / 16':'MXFP4 · E8M0 / 32')+'</h3><table><tr><th>M / N</th>'+dims.map(n=>'<th>'+n+'</th>').join('')+'</tr>'
for(const m of dims){t+='<tr><th>'+m+'</th>';for(const n of dims){
let row=pts.find(r=>r[2]==m&&r[3]==n)
if(!row){t+='<td>—</td>';continue}
let ratio=row[5],alpha=Math.min(.85,Math.abs(Math.log(ratio))*5)
let msg=id.toUpperCase()+' · '+m+' × '+n+' × '+row[4]+'　K64 '+row[6]+' µs　K96 '+row[7]+' µs'
t+='<td tabindex="0" title="'+msg+'" style="cursor:pointer;background:rgba('+(ratio>1?'70,182,152,':'228,139,89,')+alpha+')">'+ratio.toFixed(3)+'</td>'
}t+='</tr>'}el(id).innerHTML=t+'</table>'
for(const cell of el(id).querySelectorAll('[title]')) cell.onclick=cell.onfocus=()=>{el('info').textContent=cell.title}
}}
for(const s of document.querySelectorAll('select'))s.onchange=heat
heat()
el('legend').innerHTML=[1,2,4,6].map((d,i)=>'<span><i class="dot" style="background:'+col[i]+'"></i>'+d+' 级</span>').join('')
for(const name of ['bf16','nvfp4']){
let ymax=name=='bf16'?2500:9000, amin=name=='bf16'?64:256
let X=a=>58+Math.log2(a/amin)*76,Y=y=>234-202*y/ymax
let svg='<svg viewBox="0 0 468 290"><text x="12" y="17">'+name.toUpperCase()+' · TFLOP/s</text>'
for(let j=0;j<=5;j++){let v=j*ymax/5;svg+='<path stroke="#d5dfea" d="M52 '+Y(v)+'H446"/><text x="45" y="'+(Y(v)+4)+'" text-anchor="end">'+v+'</text><text text-anchor="middle" x="'+X(amin*(2**j))+'" y="253">'+amin*(2**j)+'</text>'}
svg+='<text x="245" y="277" text-anchor="middle">FLOP / B</text>'
for(const [i,d] of [1,2,4,6].entries()){
let pts=data.roof.filter(r=>r.dtype==name&&r.depth==d)
svg+='<polyline fill="none" stroke="'+col[i]+'" stroke-width="2.3" points="'+pts.map(r=>X(r.ai)+','+Y(r.tflops_median)).join(' ')+'"/>'
for(const pt of pts)svg+='<circle cx="'+X(pt.ai)+'" cy="'+Y(pt.tflops_median)+'" fill="'+col[i]+'" r="3"><title>'+d+' 级 · AI '+pt.ai+' · '+(+pt.tflops_median).toFixed(2)+' TFLOP/s</title></circle>'
}
el(name).innerHTML=svg+'</svg>'}
for(const kind of ['static','dynamic']){
const vals=data.expert.filter(r=>r.run.endsWith(kind))
el('ffn').innerHTML+='<div class="tile"><h3>'+(kind=='static'?'检查点全局缩放':'张量动态全局缩放')+'</h3><table><tr><th>token</th><th>W4A4 µs</th><th>BF16 µs</th><th>相对 L2</th></tr>'+vals.map(r=>'<tr><td>'+r.tokens+'</td><td>'+(+r.us_w4a4).toFixed(2)+'</td><td>'+(+r.us_bf16).toFixed(2)+'</td><td>'+(100*r.chain_l2_vs_w4a16).toFixed(1)+'%</td></tr>').join('')+'</table></div>'}
</script></html>"""
(root / "overview.html").write_text(
    html.replace(
        "=DATA,",
        "= " + json.dumps(dict(win=win, roof=roof, expert=expert), separators=(",", ":")) + ",",
    )
)
