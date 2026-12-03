
function input_deep1b(env, n::Int = 0)
    basedir = "data/deep1b/"
    m_i = read_fbin_n(basedir * "base.10M.fbin", n)
    m_q = read_fbin_n(basedir * "query.public.10K.fbin")
    actual_n = size(m_i, 2)
    env.input_name = "deep1b_" * num2str_u(actual_n)
    env.input_dir = "deep1b/" * num2str_u(actual_n) * "/"
    return m_i, m_q
end


function input_sift_small(env, n::Int = 0)
    basedir = "data/sift/"
    env.input_name, env.input_dir = "sift_small", "sift/small/"

    m_i = read_fvecs(basedir * "small_base.fvecs")
    m_q = read_fvecs(basedir * "small_query.fvecs")
    if (n > 0)
        m_i = m_i[:, 1:n]
        env.input_name = "sift_small_" * num2str_u(n)
        env.input_dir = "sift/small/" * num2str_u(n) * "/";
    end
    return m_i, m_q
end



function input_sift(env, n::Int = 0)
    basedir = "data/sift/"
    m_i = read_fvecs(basedir * "base.fvecs", n)
    data_n = size(m_i, 2)
    println("SIFT data size: ", data_n)
    n = size(m_i, 2)
    env.input_name = "sift_" * num2str_u(n)
    env.input_dir = "sift/" * num2str_u(n) * "/";
    m_q = read_fvecs(basedir * "query.fvecs")

    return m_i, m_q
end

function input_random(env, n, n_q, d)
    env.input_name = "rand_n" * num2str_u(n) * "_q" * string(n_q) * "_d" * string(d);
    env.input_dir = "rand/n" * num2str_u(n) * "/q" * string(n_q) * "/d" * string(d) * "/";
    f_load, m_i, m_q = load_input(env)
    if f_load
        println("Loaded input...")
        @assert((size(m_i, 2) == n) && (size(m_i, 1) == d))
        return m_i, m_q
    end
    m_i_, m_q_ = rand(d, n), rand(d, n_q)
    if env.f_save
        save_input(env, m_i_, m_q_)
    end

    return m_i_, m_q_
end
