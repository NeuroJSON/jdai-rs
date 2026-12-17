!> jdai from Fortran: read settings and arrays from a JSON document (inline lists and JData annotated,
!> compressed arrays alike), build a document of Fortran arrays, and write it as JSON and as BJData
program hello_jdata
    use jdai
    implicit none
    type(jd_value) :: cfg, out, info
    real(8), allocatable :: node(:, :)
    integer, allocatable :: elem(:, :)
    complex(8), allocatable :: phi(:, :)
    character(len=:), allocatable :: id
    real(8) :: omega
    integer :: i

    ! read: a member by JSON-Mmap path, with a default when it is absent
    cfg = jd_parse('{"Session":{"ID":"demo"},"Forward":{"Omega":4.398e8},' // &
                   '"Mesh":{"MeshNode":[[0,0,0],[1,0,0],[0,1,0],[0,0,1]],"MeshElem":[[1,2,3,4,1]]}}')
    if (.not. jd_ok(cfg)) error stop 'parse failed'
    call jd_get(cfg, '$.Session.ID', id)
    call jd_get(cfg, '$.Forward.Omega', omega, default=0d0)
    call jd_get_array(cfg, '$.Mesh.MeshNode', node)        ! 4 x 3, node(i,:) = [x y z]
    call jd_get_array(cfg, '$.Mesh.MeshElem', elem)        ! 1 x 5
    write (*, '(3A,ES10.3,A,I0,A,I0)') 'session ', id, ', omega ', omega, ', nodes ', size(node, 1), ', elements ', size(elem, 1)

    ! build: objects take ownership of the values set into them
    allocate (phi(4, 2))
    do i = 1, 4
        phi(i, :) = [cmplx(i, -i, kind=8), cmplx(2 * i, i, kind=8)]
    end do
    out = jd_object()
    info = jd_object()
    call jd_set(info, 'ID', id)
    call jd_set(info, 'Nodes', size(node, 1))
    call jd_set(out, 'Info', info)
    call jd_set(out, 'MeshNode', node)
    call jd_set(out, 'DetPhi', phi)                         ! a complex array

    call jd_save('hello_fortran.json', out, indent=2)
    call jd_save('hello_fortran.jdb', out, compression='zlib')
    write (*, '(A)') jd_dumps(jd_find(out, 'Info'))           ! info itself was taken by out
    call jd_free(out)
    call jd_free(cfg)

    ! and back
    cfg = jd_load('hello_fortran.jdb')
    call jd_get_array(cfg, 'DetPhi', phi)
    write (*, '(A,2F6.1,A,I0,A,I0)') 'DetPhi(4,2) = ', phi(4, 2), ' of ', size(phi, 1), ' x ', size(phi, 2)
    call jd_free(cfg)
end program hello_jdata
