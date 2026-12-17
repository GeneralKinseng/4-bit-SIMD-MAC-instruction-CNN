"""Prepare three isolated CV32E40P variants and invoke licensed Design Compiler."""
from pathlib import Path
import argparse, csv, hashlib, os, subprocess, shutil, sys, re, tempfile

here = Path(__file__).resolve().parent
revision = "fcd59685681bc2b58e5805497b0c59df14eda810"
upstream = "https://github.com/openhwfoundation/cv32e40p.git"
units = here.parents[1]/"src/qdot4x4/rtl"

def change(path, old, new):
    s = path.read_text()
    if s.count(old) != 1:
        raise ValueError(f"Unexpected RTL at {path}: {old!r}")
    path.write_text(s.replace(old, new))

def customize(rtl, name):
    if name == 'baseline':
        return
    op = 'ALU_' + name.upper()
    code, f3, f7 = ('1111111','000','0000000') if name=='qvdot4' else ('1111110','001','0000001')
    shutil.copy(units/f'cv32e40p_{name}.sv',rtl)
    change(rtl/'include/cv32e40p_pkg.sv', "ALU_PCKHI = 7'b0111001\n",
           f"ALU_PCKHI = 7'b0111001,\n    {op} = 7'b{code}\n")
    change(rtl/'cv32e40p_decoder.sv', '      OPCODE_LOAD,\n      OPCODE_LOAD_POST: begin',
           f"""      OPCODE_LOAD_POST: begin
        if (!PULP_XPULP && instr_rdata_i[14:12] == 3'b{f3} && instr_rdata_i[31:25] == 7'b{f7}) begin
          regfile_alu_we = 1'b1;
          rega_used_o = 1'b1;
          regb_used_o = 1'b1;
          alu_operator_o = {op};
        end else illegal_insn_o = 1'b1;
      end
      OPCODE_LOAD: begin""")
    ex = rtl/'cv32e40p_ex_stage.sv'
    change(ex,'  logic [31:0] alu_result;', '''  logic [31:0] alu_result;
  logic [31:0] dot_result;''')
    change(ex,'if (alu_en_i) regfile_alu_wdata_fw_o = alu_result;',
           f'if (alu_en_i) regfile_alu_wdata_fw_o = (alu_operator_i == {op}) ? dot_result : alu_result;')
    change(ex,'  cv32e40p_alu alu_i (', f'''  cv32e40p_{name} dot_unit_i (
    .operand_a_i(alu_operand_a_i), .operand_b_i(alu_operand_b_i), .result_o(dot_result)
  );
  cv32e40p_alu alu_i (''')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true', help='stage RTL without DC or libraries')
    parser.add_argument('--core', type=Path, help='local CV32E40P Git checkout')
    parser.add_argument('--kit', type=Path, default=Path.home()/'riscv_upm_project_core_icc')
    args = parser.parse_args()
    lib = args.kit.resolve()/'inp_data/library/sclib/db_nldm'
    dbs = [lib/('saed32rvt_'+c+'.db') for c in ('ss0p95v125c','ff1p16vn40c')]
    if not args.prepare_only:
        errors = ['Missing '+str(p) for p in dbs if not p.is_file() or not p.stat().st_size]
        if not shutil.which('dc_shell'):
            errors.append('Load the licensed Synopsys Design Compiler environment (dc_shell not on PATH).')
        if errors: sys.exit('\n'.join(errors))
    if not shutil.which('git'): sys.exit('Git required')
    root = here/'runs'
    root.mkdir(exist_ok=True)
    core = args.core or Path.home()/'master_research_wa/core/core-v-verif/core-v-cores/cv32e40p'
    if not args.core and not core.is_dir():
        core = root/'upstream'
        if not core.exists():
            subprocess.run(['git','clone','--no-checkout',upstream,str(core)],check=True)
    print('Reading pinned RTL from',core,flush=True)
    def git(*args):
        return subprocess.check_output(['git','-C',str(core),*args])
    rev = git('rev-parse','--verify',revision+'^{commit}').decode().strip()
    if rev != revision: sys.exit('Unexpected core revision')
    out = Path(tempfile.mkdtemp(prefix='dc32-',dir=str(root))).resolve()
    print('Output:',out,flush=True)
    (out/'revision.txt').write_text(rev+'\n')
    if not args.prepare_only:
        (out/'libraries.sha256').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in dbs))
    manifest = git('show',rev+':cv32e40p_manifest.flist').decode()
    files = re.findall(r'^\$\{DESIGN_RTL_DIR\}/([\w./]+\.sv)\s*$',manifest,re.M)
    files = [f for f in files if '..' not in f and not f.startswith('/')]
    assert 'cv32e40p_core.sv' in files and 'cv32e40p_register_file_ff.sv' in files
    names = ['baseline','qvdot4','qdot4x4']
    for name in names:
        dest = out/name
        rtl = dest/'rtl'
        (rtl/'include').mkdir(parents=True)
        for f in files:
            (rtl/f).write_bytes(git('show',rev+':rtl/'+f))
        for f in git('ls-tree','--name-only',rev+':rtl/include').decode().splitlines():
            if f.endswith(('.svh','.vh')): (rtl/'include'/f).write_bytes(git('show',rev+':rtl/include/'+f))
        customize(rtl,name)
        top = (rtl/'cv32e40p_core.sv').read_text()
        for p in ('PULP_XPULP','PULP_CLUSTER','FPU','PULP_ZFINX'):
            if not re.search(r'parameter\s+'+p+r'\s*=\s*0\s*,',top):
                sys.exit('Unexpected parameter default: '+p)
        extra = [] if name=='baseline' else ['cv32e40p_'+name+'.sv']
        (dest/'files.txt').write_text('\n'.join('rtl/'+f for f in extra+files)+'\n')
        shutil.copy(here/'gate.sv',dest)
        shutil.copy(here/'compile.tcl',dest)
        shutil.copy(here/'constraints.tcl',dest)
    if args.prepare_only:
        print('RTL prepared only. No synthesis performed.')
        return
    rows = []
    for name in names:
        dest = out/name
        print('Running',name,flush=True)
        with (dest/'dc.log').open('w') as log:
            ret = subprocess.run(['dc_shell','-f','compile.tcl'],cwd=dest,stdout=log,stderr=subprocess.STDOUT,
                                 env=dict(os.environ,SAED_DB=str(lib),VARIANT=name))
        output = (dest/'dc.log').read_text(errors='replace')
        required = ['area.rpt','setup.rpt','hold.rpt','qor.rpt','power.rpt','mapped.v',
                    'mapped.ddc','mapped.sdc','hierarchy.rpt','design.rpt','coverage.rpt','constraints.rpt']
        if (ret.returncode or not re.search(r'^DC_RUN_COMPLETE\s*$',output,re.M)
                or re.search(r'^\s*Error:',output,re.M)
                or any(not (dest/f).is_file() or not (dest/f).stat().st_size for f in required)):
            sys.exit(f'DC failed or reports incomplete: {dest}/dc.log')
        area = re.search(r'Total cell area:\s*([0-9.eE+-]+)',(dest/'area.rpt').read_text(errors='replace'))
        if not area or not float(area[1]) > 0: sys.exit(f'Inspect area format: {dest}/area.rpt')
        if name == 'baseline': base = float(area[1])
        delta = float(area[1])-base
        row = [name,area[1],f'{delta:.6f}',f'{100*delta/base:.4f}']
        for mode in ('setup','hold'):
            slack = re.findall(r'slack\s*\((?:MET|VIOLATED)\)\s+([0-9.eE+-]+)',(dest/(mode+'.rpt')).read_text(errors='replace'))
            row.append(min(map(float,slack)) if slack else 'REVIEW')
        rows.append(row)
    with (out/'results.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['variant','cell_area','added_area','overhead_pct','min_reported_setup_slack','min_reported_hold_slack'])
        writer.writerows(rows)
    print((out/'results.csv').read_text())
    print('Reports written. Review check_design, timing coverage and logs before using results.')

if __name__=='__main__': main()
